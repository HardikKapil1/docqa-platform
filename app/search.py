from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Chunk, Document
from app.embeddings import embed_query
from app.fusion import rrf

Mode = Literal["dense", "sparse", "hybrid"]


class Hit(BaseModel):
    chunk_id: int
    filename: str
    page: int | None
    text: str
    score: float


async def dense_ids(session: AsyncSession, query: str, limit: int) -> list[int]:
    qvec = await embed_query(query)
    stmt = select(Chunk.id).order_by(Chunk.embedding.cosine_distance(qvec)).limit(limit)
    return list((await session.scalars(stmt)).all())


# Match ANY query term (OR), not all of them. plainto_tsquery ANDs every word,
# so a long natural-language question often matches nothing at all.
_SPARSE = sql("""
    WITH q AS (
        SELECT to_tsquery('simple', array_to_string(array(
            SELECT quote_literal(lexeme)
            FROM unnest(tsvector_to_array(to_tsvector('english', :q))) AS lexeme
        ), ' | ')) AS query
    )
    SELECT c.id
    FROM chunks c, q
    WHERE c.tsv @@ q.query
    ORDER BY ts_rank_cd(c.tsv, q.query) DESC
    LIMIT :limit
""")


async def sparse_ids(session: AsyncSession, query: str, limit: int) -> list[int]:
    return list((await session.scalars(_SPARSE, {"q": query, "limit": limit})).all())


async def search(session: AsyncSession, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
    pool = max(k * 4, 20)
    rankings: list[list[int]] = []
    if mode in ("dense", "hybrid"):
        rankings.append(await dense_ids(session, query, pool))
    if mode in ("sparse", "hybrid"):
        rankings.append(await sparse_ids(session, query, pool))

    fused = rrf(rankings)[:k]
    if not fused:
        return []

    ids = [chunk_id for chunk_id, _ in fused]
    rows = await session.execute(
        select(Chunk, Document.filename).join(Document).where(Chunk.id.in_(ids))
    )
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}
    return [
        Hit(chunk_id=cid, filename=by_id[cid][1], page=by_id[cid][0].page, text=by_id[cid][0].text, score=score)
        for cid, score in fused
        if cid in by_id
    ]
