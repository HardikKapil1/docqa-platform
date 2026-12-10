"""Split text into overlapping word windows, keeping the page each chunk came from.

v1 is deliberately simple. Structure-aware chunking (headings, tables) is a
planned experiment: the eval harness should show whether it actually helps.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int | None
    position: int


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(pages: list[tuple[int | None, str]], size: int, overlap: int) -> list[TextChunk]:
    out: list[TextChunk] = []
    for page, text in pages:
        for piece in chunk_words(text, size, overlap):
            out.append(TextChunk(text=piece, page=page, position=len(out)))
    return out
