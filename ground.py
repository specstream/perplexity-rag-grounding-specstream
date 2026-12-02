"""Answers with numbered citations from the live web, on any model: SpecStream finds and reads, your LLM writes.

    python ground.py "What changed in the EU AI Act timeline this year?"
    python ground.py "..." --no-llm            print the grounded prompt only, no model needed
    python ground.py "..." --json              answer, sources and cost as JSON

1. GET /v1/web-search?speed=fast finds the pages ($1 per 1,000 searches, 937 ms median).
2. POST /v1/extract reads the top pages and keeps the passages that answer the question ($0.80 per 1,000 pages).
3. Any OpenAI compatible chat endpoint writes the answer from those passages only, citing [1], [2], ...

Reads SPECSTREAM_API_KEY, and LLM_BASE_URL, LLM_MODEL and LLM_API_KEY for the model (Ollama on this machine by default).
Standard library only, Python 3.9+.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("SPECSTREAM_API_BASE", "https://api.specstream.ai")
SEARCH_USD, PAGE_USD = 0.001, 0.0008
SYSTEM = (
    "Answer the question using only the numbered sources. Cite each claim with its source number in brackets, "
    "like [2]. If the sources do not answer it, say so. Give dates and numbers exactly as the sources print them."
)


class GroundingError(RuntimeError):
    pass


def _post_or_get(url: str, headers: dict, body: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    if data:
        headers = {**headers, "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers={"Accept": "application/json", "User-Agent": "perplexity-rag-grounding-specstream/1.0", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)
            err = detail.get("error")
            message = err.get("message") if isinstance(err, dict) else err or detail.get("message")
        except ValueError:
            message = error.reason
        finally:
            error.close()
        raise GroundingError(f"{urllib.parse.urlsplit(url).netloc}: HTTP {error.code}: {message}") from None


def _key() -> str:
    key = os.environ.get("SPECSTREAM_API_KEY", "")
    if not key:
        raise SystemExit("Set SPECSTREAM_API_KEY. Create a key under Agents & API at https://specstream.ai/workspace")
    return key


def search(question: str, num: int) -> list[dict]:
    query = urllib.parse.urlencode({"q": question, "speed": "fast", "num": num})
    reply = _post_or_get(f"{API}/v1/web-search?{query}", {"Authorization": f"Bearer {_key()}"})
    return (reply.get("data") or {}).get("sources") or []


def read(urls: list[str], question: str, max_chars: int) -> dict[str, dict]:
    if not urls:
        return {}
    body = {"urls": urls[:20], "format": "markdown", "query": question[:2000], "max_chars": max_chars}
    reply = _post_or_get(f"{API}/v1/extract", {"Authorization": f"Bearer {_key()}"}, body)
    return {p.get("url"): p for p in (reply.get("data") or {}).get("results") or [] if p.get("url")}


def gather(question: str, results: int = 8, pages: int = 5, max_chars: int = 3000) -> dict:
    """The sources for one question: each with its number, url, title, date and the text the model may use."""
    found = [s for s in search(question, results) if s.get("url")]
    read_pages = read([s["url"] for s in found[:pages]], question, max_chars)
    sources = []
    for source in found:
        page = read_pages.get(source["url"]) or {}
        text = page.get("text") if page.get("status") == "ok" else ""
        sources.append({
            "n": len(sources) + 1,
            "url": source["url"],
            "title": page.get("title") or source.get("title") or source["url"],
            "published": page.get("published") or source.get("published"),
            "text": (text or source.get("snippet") or "").strip(),
            "read": bool(text),
        })
    sources = [s for s in sources if s["text"]]
    for n, source in enumerate(sources, 1):
        source["n"] = n
    cost = SEARCH_USD + PAGE_USD * min(pages, len(found))
    return {"question": question, "sources": sources, "cost_usd": round(cost, 6)}


def prompt(grounded: dict) -> list[dict]:
    blocks = []
    for s in grounded["sources"]:
        dated = f" (published {s['published']})" if s.get("published") else ""
        blocks.append(f"[{s['n']}] {s['title']}{dated}\n{s['url']}\n{s['text']}")
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {grounded['question']}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def answer(grounded: dict, base_url: str, model: str, api_key: str = "") -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    reply = _post_or_get(base_url.rstrip("/") + "/chat/completions", headers,
                         {"model": model, "messages": prompt(grounded), "temperature": 0.1}, timeout=300)
    choices = reply.get("choices") or [{}]
    return ((choices[0].get("message") or {}).get("content") or "").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live web answers with citations, on any model")
    parser.add_argument("question")
    parser.add_argument("--results", type=int, default=8, help="search results to rank (1 to 100)")
    parser.add_argument("--pages", type=int, default=5, help="top pages to read (1 to 20)")
    parser.add_argument("--max-chars", type=int, default=3000, help="passage text kept per page")
    parser.add_argument("--no-llm", action="store_true", help="print the grounded prompt and stop")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        grounded = gather(args.question, args.results, min(args.pages, 20), args.max_chars)
        if args.no_llm:
            print(prompt(grounded)[1]["content"])
            return 0
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        model = os.environ.get("LLM_MODEL", "llama3.1")
        text = answer(grounded, base, model, os.environ.get("LLM_API_KEY", ""))
    except GroundingError as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"answer": text, "model": model, **grounded}, indent=2))
        return 0
    print(text + "\n\nSources:")
    for s in grounded["sources"]:
        print(f"[{s['n']}] {s['title']}  {s['url']}")
    print(f"\nSpecStream cost, at most: ${grounded['cost_usd']:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
