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
uv run python -m evals.run_eval --ingest      # ingest sample docs and compare the modes
uv run uvicorn app.main:app --reload          # API at http://localhost:8000/docs
```

The first run downloads the embedding model (about 130 MB).

## API

| Method | Path | Body |
|---|---|---|
| POST | `/documents` | multipart file upload (`.pdf`, `.md`, `.txt`) |
| POST | `/search` | `{"query": "...", "k": 5, "mode": "hybrid"}` |
| GET | `/health` | none |

## Results

Output of `python -m evals.run_eval --ingest` on the bundled sample corpus (one handbook, 5 chunks, 14 golden queries), run locally:

| mode | hit@1 | hit@3 | hit@5 | MRR | ms/query |
|---|---|---|---|---|---|
| sparse | 0.86 | 1.00 | 1.00 | 0.93 | 2.8 |
| dense | 0.86 | 1.00 | 1.00 | 0.92 | 10.1 |
| hybrid | 0.86 | 1.00 | 1.00 | 0.93 | 11.1 |

**Read these with care.** With only 5 chunks, a top-5 result list is the whole corpus, so hit@5 = 1.00 is guaranteed, and the modes can't be told apart. The useful takeaways so far are that the pipeline works end to end and that dense retrieval costs about 7–8 ms more per query than sparse (embedding the query). A larger real corpus and golden set is the next roadmap item, and these numbers will be replaced then.

## Design notes

- **Why the sparse query uses OR:** `plainto_tsquery` requires every word to match, so a long natural-language question often returns nothing. This project builds an OR query from the question's stemmed words and lets `ts_rank_cd` order the results.
- **Why RRF:** cosine distance and `ts_rank` are on different scales. RRF merges by rank instead (`1 / (60 + rank)`), so neither score needs calibrating.
- **Why embeddings run in a worker thread:** the embedding model is CPU-bound, and running it in a worker thread keeps the async event loop responsive.

## Roadmap

- [ ] Larger, real corpus (public PDFs) and a bigger golden set
- [ ] Structure-aware chunking (headings, tables), compared with word windows
- [ ] Cross-encoder reranker, with its latency cost measured
- [ ] Answer generation with citations, and a faithfulness metric
- [ ] Alembic migrations, CI with GitHub Actions, deployed demo
