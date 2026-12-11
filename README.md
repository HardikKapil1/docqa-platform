# DocQA Platform

A document search service for retrieval-augmented generation (RAG), with a built-in evaluation harness. Every retrieval change is measured against a golden set instead of judged by eye.

Work in progress toward a multi-tenant document Q&A platform with built-in quality evaluation. The [roadmap](#roadmap) lists what is still to come.

- **Ingestion:** PDF, Markdown and text files are split into overlapping chunks, embedded locally (BGE-small via fastembed) and stored in PostgreSQL.
- **Retrieval:** three modes:
  - `sparse`: Postgres full-text search, matching any query term
  - `dense`: pgvector cosine similarity with an HNSW index
  - `hybrid`: both lists merged with Reciprocal Rank Fusion
- **Evaluation:** hit@1/3/5, MRR and latency for each mode, plus a list of the queries each mode missed.

## Run it

Requirements: [uv](https://docs.astral.sh/uv/) and Docker Desktop. uv installs Python 3.12 for you if it's missing.

```bash
docker compose up -d                          # Postgres 16 + pgvector on port 5433
uv sync                                       # create .venv and install locked dependencies

uv run pytest                                 # unit tests, no DB needed
uv run uvicorn app.main:app --reload          # API at http://localhost:8000/docs

# evaluation on the FastAPI docs
uv run python -m evals.fetch_fastapi_docs                    # download the pinned docs (FastAPI 0.167.0)
uv run python -m evals.run_eval --corpus fastapi --ingest    # embed them (a few minutes on CPU), then evaluate
uv run python -m evals.run_eval --corpus fastapi             # re-run the eval without re-ingesting
```

The first run downloads the embedding model (about 70 MB).

## API

| Method | Path | Body |
|---|---|---|
| POST | `/documents` | multipart file upload (`.pdf`, `.md`, `.txt`) |
| POST | `/search` | `{"query": "...", "k": 5, "mode": "hybrid"}` |
| GET | `/health` | none |

## Results

**Corpus:** the English FastAPI docs, pinned to release 0.167.0: 158 Markdown files, 1,447 chunks of 100 words. The release notes are left out because they're a changelog, not documentation.

**Golden set:** 50 queries in [`evals/golden_fastapi.jsonl`](evals/golden_fastapi.jsonl). Each query has a `must_contain` phrase copied from the page that answers it, checked to match only chunks that really answer the question. The queries are written the way a user would ask, so most of them share few or no words with the answer. For example, *"my React app on another domain gets blocked when it calls my API"* is answered by the CORS page.

Output of `uv run python -m evals.run_eval --corpus fastapi`, run locally:

| mode | hit@1 | hit@3 | hit@5 | MRR | ms/query |
|---|---|---|---|---|---|
| sparse | 0.06 | 0.16 | 0.20 | 0.12 | 7.3 |
| dense | 0.32 | 0.42 | 0.48 | 0.38 | 18.5 |
| hybrid | 0.26 | 0.42 | 0.48 | 0.35 | 20.1 |

What these numbers say:

- **Keyword search fails on how users actually ask.** Sparse finds the answer in the top 5 for only 1 query in 5, because the query words rarely appear in the answer.
- **Dense is the strongest single mode**, but it still misses about half the queries in the top 5. There's plenty of room for improvement, and that's what the next experiments need.
- **Hybrid doesn't beat dense here.** It ties at hit@3 and hit@5 and is worse at hit@1. RRF gives the weak sparse list the same weight as the dense list, so sparse's wrong guesses sometimes push the right chunk down. Weighted fusion and a reranker are the obvious next experiments.
- **Latency:** dense costs about 11 ms more per query than sparse, mostly from embedding the query. These are single local runs, so treat the timings as rough.

A known limitation: FastAPI's Markdown pulls its code examples in from separate files (`{* ../../docs_src/... *}`), so the code samples themselves aren't in the corpus, only the prose around them.

The original 5-chunk sample corpus (`uv run python -m evals.run_eval --ingest`) is still there as a smoke test. At that size, a top-5 result list is the whole corpus, so its scores can't tell the modes apart.

## Design notes

- **Why the sparse query uses OR:** `plainto_tsquery` requires every word to match, so a long natural-language question often returns nothing. This project builds an OR query from the question's stemmed words and lets `ts_rank_cd` order the results.
- **Why RRF:** cosine distance and `ts_rank` are on different scales. RRF merges by rank instead (`1 / (60 + rank)`), so neither score needs calibrating.
- **Why embeddings run in a worker thread:** the embedding model is CPU-bound, and running it in a worker thread keeps the async event loop responsive.

## Roadmap

- [x] Larger, real corpus (FastAPI docs) and a bigger golden set (50 queries)
- [ ] Weighted fusion, since hybrid with plain RRF doesn't beat dense yet
- [ ] Structure-aware chunking (headings, tables), compared with word windows
- [ ] Cross-encoder reranker, with its latency cost measured
- [ ] Answer generation with citations, and a faithfulness metric
- [ ] Alembic migrations, CI with GitHub Actions, deployed demo
