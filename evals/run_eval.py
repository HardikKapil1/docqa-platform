"""Run the golden set against dense, sparse and hybrid retrieval and print a comparison.

    python -m evals.run_eval            # evaluate what is already ingested
    python -m evals.run_eval --ingest   # reset the DB, ingest evals/sample_docs, then evaluate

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


async def ingest_samples() -> None:
    async with SessionLocal() as session:
        await session.execute(delete(Document))
        await session.commit()
        for path in sorted((HERE / "sample_docs").iterdir()):
            _, n = await ingest(session, path.name, path.read_bytes())
            print(f"ingested {path.name}: {n} chunks")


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
    parser.add_argument("--ingest", action="store_true", help="reset the DB and ingest evals/sample_docs first")
    parser.add_argument("--golden", default=str(HERE / "golden.jsonl"))
    args = parser.parse_args()

    await init_db()
    if args.ingest:
        await ingest_samples()
    golden = [json.loads(line) for line in Path(args.golden).read_text(encoding="utf-8").splitlines() if line.strip()]
    await evaluate(golden)
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
