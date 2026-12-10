import pytest

from app.chunking import chunk_pages, chunk_words
from app.fusion import rrf
from app.metrics import first_relevant_rank, hit_at_k, mrr


def test_chunk_words_overlaps_and_covers_every_word():
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_words(" ".join(words), size=4, overlap=1)
    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_chunk_words_short_and_empty_text():
    assert chunk_words("one two", size=4, overlap=1) == ["one two"]
    assert chunk_words("   ", size=4, overlap=1) == []


def test_chunk_words_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_words("a b c", size=3, overlap=3)


def test_chunk_pages_keeps_page_and_global_position():
    chunks = chunk_pages([(1, "a b c"), (2, "d e f")], size=2, overlap=0)
    assert [(c.page, c.position, c.text) for c in chunks] == [
        (1, 0, "a b"), (1, 1, "c"), (2, 2, "d e"), (2, 3, "f"),
    ]


def test_rrf_rewards_items_ranked_by_both_lists():
    fused = [item for item, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[0] == 1  # ranks 1 and 2
    assert fused[1] == 3  # ranks 3 and 1
    assert set(fused) == {1, 2, 3, 4}


def test_rrf_single_list_keeps_order():
    assert [item for item, _ in rrf([[5, 9, 2]])] == [5, 9, 2]


def test_metrics():
    assert first_relevant_rank(["x", "yes", "yes"], lambda s: s == "yes") == 2
    assert first_relevant_rank(["x"], lambda s: s == "yes") is None
    ranks = [1, 3, None, 2]
    assert hit_at_k(ranks, 1) == 0.25
    assert hit_at_k(ranks, 3) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)
