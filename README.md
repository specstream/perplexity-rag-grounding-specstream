# Live web answers with citations on any model: SpecStream grounding for open LLMs

Perplexity style answers on the model you run. [SpecStream](https://specstream.ai/search-api?src=gh-rag-grounding), the live web data engine, finds the pages and reads the passages that answer the question; your model (Llama, Qwen, Mistral, DeepSeek or any hosted one behind an OpenAI compatible endpoint) writes the answer from those passages only and cites them as [1], [2], ... One file, standard library only, Python 3.9+.

| Step | SpecStream API | Price |
|---|---|---|
| Find the pages | `GET /v1/web-search?speed=fast` | $1 per 1,000 searches, 937 ms median |
| Read the top 5 and keep the passages that answer | `POST /v1/extract` with `query` | $0.80 per 1,000 pages |
| Write the answer with citations | your model | yours |

So a grounded answer costs at most half a cent of SpecStream: one fast search and five pages. The search it stands on is first on WideSearch and scores 99 on SimpleQA Verified ([benchmarks](https://specstream.ai/benchmarks)), and each source carries the date the page states.

## Run

```bash
git clone https://github.com/specstream/perplexity-rag-grounding-specstream
cd perplexity-rag-grounding-specstream

export SPECSTREAM_API_KEY=your_key       # Agents & API at specstream.ai/workspace; $2 free credit, no card
python ground.py "What did the latest FOMC statement say about rates?" --no-llm      # the grounded prompt, no model needed

ollama pull llama3.1                     # or point LLM_BASE_URL at vLLM, LM Studio, OpenRouter, Groq, Together or OpenAI
python ground.py "What did the latest FOMC statement say about rates?"
```

It prints the model's answer with its [n] citations, then `Sources:` with each number, title and URL, then the most the SpecStream calls cost (with the defaults, $0.0050).

| Variable | Default | |
|---|---|---|
| `SPECSTREAM_API_KEY` | | your SpecStream key |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | any OpenAI compatible `/chat/completions` |
| `LLM_MODEL` | `llama3.1` | the model name that endpoint takes |
| `LLM_API_KEY` | | sent only to `LLM_BASE_URL`, never to SpecStream |

`--results` sets how many search results to rank, `--pages` how many to read (up to 20 in one call), `--max-chars` how much passage text each page gives, and `--json` returns the answer, every source with its number, URL, title, date and text, and the cost.

## In your code

```python
from ground import gather, prompt, answer

grounded = gather("Which countries ratified the treaty this year?", pages=5)
messages = prompt(grounded)                       # system rule plus numbered sources, for any chat API
text = answer(grounded, "http://localhost:11434/v1", "qwen2.5")
```

A page that refuses the read gives its search snippet instead, so a source is never empty, and every source keeps its URL for the citation.

## Already on the Perplexity Search API?

SpecStream answers it in its own shape: set the base address to `https://api.specstream.ai/perplexity` and send `POST /perplexity/search` with your SpecStream key as the Bearer token. Guide: [specstream.ai/migrate/perplexity](https://specstream.ai/migrate/perplexity).

## Test

```bash
python -m unittest discover -s tests -v     # offline: a local fake plays SpecStream and the model, with null and empty fields
python tests/live_check.py                  # live and free: both SpecStream routes answer and ask for a key
```

## Links

* Search API: [specstream.ai/search-api](https://specstream.ai/search-api)
* Extract API: [specstream.ai/extract-api](https://specstream.ai/extract-api)
* MCP server for agents: [specstream.ai/docs/mcp](https://specstream.ai/docs/mcp)
* Prices: [specstream.ai/pricing](https://specstream.ai/pricing), and the [Monthly Pro Pass](https://specstream.ai/v1/billing/credit-plans/checkout?plan=starter) at $49 a month: 5,000 ready list rows a month and $49 of API credit

## Related data and plans

* Side by side: [SerpApi alternative](https://specstream.ai/alternatives/serpapi), [Exa alternative](https://specstream.ai/alternatives/exa), [Tavily alternative](https://specstream.ai/alternatives/tavily), [Firecrawl alternative](https://specstream.ai/alternatives/firecrawl)
* Open samples with DOIs: [SpecStream tools](https://zenodo.org/records/23904369) and [Open Web Authority 100K](https://zenodo.org/records/24798026)
* API reference, quickstarts and the MCP server: [specstream.ai/docs](https://specstream.ai/docs)
* Every request ready to run in Postman: [SpecStream API collection](https://www.postman.com/specstream-9463290/specstream/collection/b1o0cmn/specstream-api)
* Ready datasets searched in plain words: [dataset finder](https://specstream.ai/tools/dataset-finder)
* Current offers: [specstream.ai/deals](https://specstream.ai/deals)
* Monthly plans: Starter $49, Growth $199 and Scale $499, each fee paid back as API credit; Enterprise from $2,500 a month. Every new account starts with $2 of credit, no card: [specstream.ai/pricing](https://specstream.ai/pricing)

## License

MIT
