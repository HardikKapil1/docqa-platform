"""Reciprocal Rank Fusion: merge several ranked lists without comparing their raw scores.

Dense (cosine) and sparse (ts_rank) scores live on different scales, so we fuse
by rank instead: score(doc) = sum over lists of 1 / (k + rank), rank from 1.
"""


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
