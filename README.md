# Handbook assistant: RAG over internal company documents

A demo of a question-answering assistant for an internal knowledge base. Employees ask in plain language and get a short answer that cites the exact paragraphs it came from. Each person only gets answers from documents their role is allowed to read.

The documents belong to **Quillmark**, a made-up company: 10 Markdown policies and one PDF. Topics include time off, remote work, expenses, security, equipment, parental leave, engineering onboarding, incident response, performance reviews (managers only) and salary bands (HR only).

> Status: a demo project. Retrieval, access control, the API and the web page run and are tested. The tests run the Claude part against a scripted fake client. It has not yet been run against the live Claude API.

## What it does

- **Hybrid search.**
  - A BM25 keyword index and local embeddings (`BAAI/bge-small-en-v1.5` via fastembed, CPU, no external service).
  - The two are merged with reciprocal rank fusion.
- **Access control before retrieval.**
  - Each document declares an audience (`all`, `engineering`, `managers`, `hr`), and each role maps to the audiences it can read.
  - Filtering happens before scoring, so a restricted paragraph never reaches the model, the citations or the API response.
  - Switching role starts a new conversation, so earlier answers can't leak across roles.
- **Answers with real citations.**
  - Claude (`claude-opus-5-5`) calls a `search_handbook` tool as often as it needs (capped at 3 searches per question).
  - Results go back as `search_result` blocks with citations enabled, one text block per paragraph.
  - The API returns which paragraphs each sentence is based on. The page shows them as numbered sources with the quoted text.
- **Says when the handbook doesn't cover it** instead of guessing, and points to the team that owns the topic.
- **Incremental indexing.**
  - Documents are fingerprinted, so only changed files are re-chunked and re-embedded.
  - Changing the embedding model rebuilds the index.
  - A broken file is reported and skipped; the rest still load.
- **Section-aware chunking.**
  - Chunks follow document headings, and the heading path is part of the search text.
  - PDF text is split into sections by a heading heuristic, with wrapped lines joined back into paragraphs.
- **Degrades cleanly.**
  - If the Claude API is unavailable, search still works.
  - The page then shows the passages the search found instead of an answer.

## Run it

Everything runs in Docker. Nothing is installed on the host.

```bash
# web app on http://127.0.0.1:8000 (set PORT=... if 8000 is taken)
ANTHROPIC_API_KEY=... docker compose up --build app

# tests
docker compose run --rm --build test

# retrieval evaluation (no API calls)
docker compose run --rm test docs-assistant eval

# search from the command line
docker compose run --rm test docs-assistant search "hotel limit in Paris" --role employee
```

Without `ANTHROPIC_API_KEY` the app still starts. In that case search works and the page shows the retrieved passages instead of an answer.

The `docs/` folder is mounted read-only, so you can edit or add documents and restart the container to re-index. A document needs front matter like this:

```yaml
---
title: Expenses and business travel
audience: all          # all | engineering | managers | hr
owner: Finance
updated: 2026-11-02
---
```

For a PDF, put the same fields in `<file>.pdf.meta.json`.

## Retrieval quality

`docs-assistant eval` runs two sets of hand-written cases against the real embedding model:

- `evals/retrieval.jsonl` has 40 cases:
  - 32 natural questions, phrased differently from the documents ("I left my laptop on the train, what should I do?");
  - 4 cases where a role asks about a document it can't read;
  - 4 questions the handbook doesn't answer.
- `evals/exact_terms.jsonl` has 8 lookups of exact terms: codes, commands, an email address.

Measured results (k=5):

| Cases | Mode | hit@1 | hit@3 | right section in top 3 | MRR | access leaks |
|---|---|---|---|---|---|---|
| 32 natural questions | BM25 only | 84% | 94% | 88% | 0.89 | 0/4 |
| | embeddings only | 94% | 100% | 97% | 0.97 | 0/4 |
| | **hybrid (default)** | 88% | 97% | 94% | 0.93 | 0/4 |
| 8 exact terms | BM25 only | 100% | 100% | 100% | 1.00 | |
| | embeddings only | 88% | 100% | 100% | 0.94 | |
| | **hybrid (default)** | 100% | 100% | 100% | 1.00 | |

What the numbers say:

- **Natural questions:** embeddings alone rank best on this set.
- **Exact terms** (`SEV2`, `pnpm setup:dev`, an email address): embeddings alone miss some.
- **Default:** hybrid, because it holds up on both kinds of query. `SEARCH_MODE` switches it.
- **Access:** no restricted document appeared in any role's results, in any mode.
- **Off-topic questions:** a similarity threshold drops only clearly unrelated ones (1 of 4 here). A question like "What is Quillmark's share price today?" scores as high as a real one. So deciding that the handbook doesn't cover something is left to the model, as the system prompt tells it to. That part has not been measured against the live model yet.

## How it is built

```
docs/            source documents (Markdown with front matter, PDF)
src/docs_assistant/
  loaders.py     front matter, PDF text, validation
  chunking.py    section-aware chunks, paragraphs kept as citation units
  embeddings.py  fastembed embedder; a hashing embedder for tests
  store.py       SQLite index with per-document fingerprints
  search.py      BM25, dense search, rank fusion, role filtering
  assistant.py   Claude tool loop, search_result blocks, citation mapping
  app.py         FastAPI: /api/ask, /api/search, /api/documents
  evaluate.py    retrieval metrics
  static/        the web page (no build step)
evals/           retrieval test cases
tests/           pytest: 37 tests, no network
```

Notes on the Claude part:

- **History:** append-only. If a turn fails, is refused or hits the call limit, it is rolled back, so the next question starts from a consistent history.
- **Citation numbering:** `search_result_index` counts results across the whole conversation, so the session keeps that list to map a citation back to its chunk.
- **Requests:**
  - The system prompt is cached.
  - Effort is `low`.
  - Server-side refusal fallback is on.
- **Prompt injection:** document and user text are treated as data, not instructions.

## License

MIT
