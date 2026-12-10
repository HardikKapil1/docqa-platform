"""Local embeddings with fastembed (ONNX, no GPU or API key needed).

The model call is CPU-bound, so it runs in a worker thread to keep the event loop free.
"""

import asyncio
from functools import lru_cache

from fastembed import TextEmbedding

from app.config import settings


@lru_cache
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=settings.embedding_model)


def _embed_passages(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _model().passage_embed(texts)]


def _embed_query(query: str) -> list[float]:
    # query_embed adds the instruction prefix that BGE models expect for queries.
    return next(iter(_model().query_embed(query))).tolist()


async def embed_passages(texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(_embed_passages, texts)


async def embed_query(query: str) -> list[float]:
    return await asyncio.to_thread(_embed_query, query)
