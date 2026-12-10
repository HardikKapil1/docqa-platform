"""Retrieval metrics for a golden set where each query has one expected answer phrase."""

from collections.abc import Callable, Sequence


def first_relevant_rank[T](results: Sequence[T], is_relevant: Callable[[T], bool]) -> int | None:
    for rank, item in enumerate(results, start=1):
        if is_relevant(item):
            return rank
    return None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)
