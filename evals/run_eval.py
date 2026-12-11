"""Run the golden set against dense, sparse and hybrid retrieval and print a comparison.

    python -m evals.run_eval                            # evaluate what is already ingested
    python -m evals.run_eval --ingest                   # reset the DB, ingest the sample docs, evaluate
    python -m evals.run_eval --corpus fastapi --ingest  # same for the FastAPI docs (fetch them first)

A query counts as answered at rank r if the r-th retrieved chunk contains its
`must_contain` phrase (case-insensitive).
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from sqlalchemy import delete

from app.db import Document, SessionLocal, engine, init_db
from app.ingest import ingest
from app.metrics import first_relevant_rank, hit_at_k, mrr
from app.search import search

HERE = Path(__file__).parent
MODES = ("sparse", "dense", "hybrid")
K = 5

# corpus name -> (folder of documents, golden set for those documents)
CORPORA = {
    "sample": (HERE / "sample_docs", HERE / "golden.jsonl"),
    "fastapi": (HERE / "corpus" / "fastapi", HERE / "golden_fastapi.jsonl"),
}


async def ingest_corpus(docs_dir: Path) -> None:
    if not docs_dir.is_dir():
        raise SystemExit(f"{docs_dir} not found (for fastapi, run: python -m evals.fetch_fastapi_docs)")
    files = sorted(p for p in docs_dir.rglob("*") if p.is_file())
    total = 0
    async with SessionLocal() as session:
        await session.execute(delete(Document))
        await session.commit()
        for path in files:
            # Store the path relative to the corpus, e.g. "tutorial/body.md": several folders
            # have an index.md, so the bare file name would be ambiguous.
            _, n = await ingest(session, path.relative_to(docs_dir).as_posix(), path.read_bytes())
            total += n
    print(f"ingested {len(files)} files from {docs_dir.name}: {total} chunks")


async def evaluate(golden: list[dict]) -> None:
    print(f"\n{'mode':<8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6} {'ms/query':>9}")
    misses: dict[str, list[str]] = {}
    async with SessionLocal() as session:
        for mode in MODES:
            ranks = []
            start = time.perf_counter()
            for item in golden:
                hits = await search(session, item["query"], k=K, mode=mode)
                phrase = item["must_contain"].lower()
                rank = first_relevant_rank(hits, lambda h: phrase in h.text.lower())
                ranks.append(rank)
                if rank is None:
                    misses.setdefault(mode, []).append(item["query"])
            ms = (time.perf_counter() - start) * 1000 / len(golden)
            print(f"{mode:<8} {hit_at_k(ranks, 1):>6.2f} {hit_at_k(ranks, 3):>6.2f} "
                  f"{hit_at_k(ranks, 5):>6.2f} {mrr(ranks):>6.2f} {ms:>9.1f}")
    for mode, queries in misses.items():
        print(f"\nmissed by {mode} (not in top {K}):")
        for q in queries:
            print(f"  - {q}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=CORPORA, default="sample")
    parser.add_argument("--ingest", action="store_true", help="reset the DB and ingest the corpus first")
    parser.add_argument("--golden", help="golden set to use instead of the corpus default")
    args = parser.parse_args()
    docs_dir, golden_path = CORPORA[args.corpus]
    golden_path = Path(args.golden) if args.golden else golden_path

    await init_db()
    if args.ingest:
        await ingest_corpus(docs_dir)
    lines = golden_path.read_text(encoding="utf-8").splitlines() if golden_path.exists() else []
    golden = [json.loads(line) for line in lines if line.strip()]
    if golden:
        await evaluate(golden)
    else:
        print(f"no golden queries in {golden_path.name} yet, skipping evaluation")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
