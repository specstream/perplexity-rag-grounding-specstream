"""Offline tests: one local fake plays SpecStream and an OpenAI compatible model, so no key and no model are needed.

    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import os
import pathlib
import sys
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ground  # noqa: E402

SEEN = []
SOURCES = [
    {"url": "https://eur-lex.example/act", "title": "Regulation text", "snippet": "The act applies from 2 August 2026.", "site": None, "published": "2024-07-12"},
    {"url": "https://news.example/delay", "title": "Delay proposed", "snippet": "A delay was proposed.", "site": None, "published": None},
    {"url": "https://blocked.example/x", "title": "Blocked", "snippet": "Snippet stands in for a refused page.", "site": None, "published": None},
    {"url": "https://empty.example/y", "title": None, "snippet": "", "site": None, "published": None},
    {"url": None, "title": "no url", "snippet": "dropped"},
]


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, body):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        SEEN.append(("GET", url.path, dict(urllib.parse.parse_qsl(url.query)), self.headers.get("Authorization")))
        if self.headers.get("Authorization") != "Bearer test_key_placeholder":
            return self.send(401, {"error": {"code": "unauthorized", "message": "Missing API key."}})
        return self.send(200, {"data": {"request_id": "r", "query": "q", "answer": None, "sources": SOURCES, "took_ms": 800, "price_usd": 0.001}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        SEEN.append(("POST", self.path, body, self.headers.get("Authorization")))
        if self.path == "/v1/extract":
            results = []
            for u in body["urls"]:
                if "blocked" in u:
                    results.append({"url": u, "status": "blocked", "title": None, "text": "", "published": None})
                elif "empty" in u:
                    results.append({"url": u, "status": "empty", "title": None, "text": "", "published": None})
                else:
                    results.append({"url": u, "status": "ok", "title": None if "news" in u else "EU AI Act", "text": f"Passage from {u}.", "published": None})
            return self.send(200, {"data": {"request_id": "r", "results": results, "took_ms": 600, "price_usd": 0.0024}})
        if self.path == "/llm/v1/chat/completions":
            if body["model"] == "fails":
                return self.send(500, {"error": {"message": "model crashed"}})
            return self.send(200, {"choices": [{"message": {"role": "assistant", "content": " It applies from 2 August 2026 [1]. "}}]})
        return self.send(404, {"error": "no route"})


class GroundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        ground.API = cls.base

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        SEEN.clear()
        os.environ["SPECSTREAM_API_KEY"] = "test_key_placeholder"
        os.environ["LLM_BASE_URL"] = self.base + "/llm/v1"   # never a real model in tests
        os.environ["LLM_MODEL"] = "local-test-model"
        os.environ.pop("LLM_API_KEY", None)

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ground.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_gather_reads_top_pages_and_falls_back_to_snippets(self):
        grounded = ground.gather("When does the EU AI Act apply?", results=8, pages=4)
        self.assertEqual([s["n"] for s in grounded["sources"]], [1, 2, 3])
        first, second, third = grounded["sources"]
        self.assertEqual((first["title"], first["published"], first["read"]), ("EU AI Act", "2024-07-12", True))
        self.assertEqual(second["title"], "Delay proposed")
        self.assertEqual((third["text"], third["read"]), ("Snippet stands in for a refused page.", False))
        search, extract = SEEN
        self.assertEqual(search[2]["speed"], "fast")
        self.assertEqual(extract[2]["urls"], [s["url"] for s in SOURCES[:4]])
        self.assertEqual(extract[2]["query"], "When does the EU AI Act apply?")
        self.assertEqual(grounded["cost_usd"], 0.0042)

    def test_answer_with_numbered_sources(self):
        code, out, err = self.run_main("When does the EU AI Act apply?")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("It applies from 2 August 2026 [1]."))
        self.assertIn("[1] EU AI Act  https://eur-lex.example/act", out)
        llm = SEEN[-1]
        self.assertEqual(llm[1], "/llm/v1/chat/completions")
        self.assertIsNone(llm[3])
        self.assertEqual(llm[2]["model"], "local-test-model")
        self.assertIn("[1] EU AI Act (published 2024-07-12)", llm[2]["messages"][1]["content"])
        self.assertIn("SpecStream cost", err)

    def test_llm_key_goes_only_to_the_llm(self):
        os.environ["LLM_API_KEY"] = "llm_placeholder"
        self.run_main("q")
        self.assertEqual(SEEN[-1][3], "Bearer llm_placeholder")
        self.assertTrue(all(call[3] == "Bearer test_key_placeholder" for call in SEEN[:-1]))

    def test_no_llm_and_json(self):
        code, out, _ = self.run_main("q", "--no-llm")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("Sources:\n\n[1] EU AI Act"))
        self.assertFalse(any(call[1].endswith("/chat/completions") for call in SEEN))
        code, out, _ = self.run_main("q", "--json")
        data = json.loads(out)
        self.assertEqual((data["model"], len(data["sources"])), ("local-test-model", 3))

    def test_errors_exit_cleanly(self):
        os.environ["LLM_MODEL"] = "fails"
        code, _, err = self.run_main("q")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 500: model crashed", err)
        os.environ["SPECSTREAM_API_KEY"] = "wrong"
        code, _, err = self.run_main("q")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 401: Missing API key.", err)

    def test_no_key_stops_before_any_call(self):
        os.environ.pop("SPECSTREAM_API_KEY")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            ground.main(["q"])
        self.assertEqual(SEEN, [])

    def test_no_key_in_the_repo(self):
        self.assertIn("SPECSTREAM_API_KEY=your_specstream_key", (ROOT / ".env.example").read_text())
        for path in ROOT.rglob("*"):
            if path.is_file() and ".git" not in path.parts and path.suffix in {".py", ".md", ".example"}:
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"(ss_(live|test)|sk-[A-Za-z0-9]{20,})_?[A-Za-z0-9]{16,}", path)


if __name__ == "__main__":
    unittest.main()
