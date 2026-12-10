# RAG Eval Lab

A document search service for retrieval-augmented generation (RAG), with a built-in evaluation harness. Every retrieval change is measured against a golden set instead of judged by eye.

- **Ingestion:** PDF, Markdown and text files are split into overlapping chunks, embedded locally (BGE-small via fastembed) and stored in PostgreSQL.
- **Retrieval:** three modes:
  - `sparse`: Postgres full-text search, matching any query term
  - `dense`: pgvector cosine similarity with an HNSW index
  - `hybrid`: both lists merged with Reciprocal Rank Fusion
- **Evaluation:** hit@1/3/5, MRR and latency for each mode, plus a list of the queries each mode missed.

## Run it

Requirements: Python 3.12 and Docker Desktop.

```bash
docker compose up -d                      # Postgres 16 + pgvector on port 5433
python -m venv .venv
.venv\Scripts\activate                    # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

pytest                                    # unit tests, no DB needed
python -m evals.run_eval --ingest         # ingest sample docs and compare the modes
uvicorn app.main:app --reload             # API at http://localhost:8000/docs
```

The first run downloads the embedding model (about 130 MB).

## API

| Method | Path | Body |
|---|---|---|
| POST | `/documents` | multipart file upload (`.pdf`, `.md`, `.txt`) |
| POST | `/search` | `{"query": "...", "k": 5, "mode": "hybrid"}` |
| GET | `/health` | none |

## Results

_Fill in from `python -m evals.run_eval` output. Use real numbers only._

| mode | hit@1 | hit@3 | hit@5 | MRR | ms/query |
|---|---|---|---|---|---|
| sparse | | | | | |
| dense | | | | | |
| hybrid | | | | | |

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
