import asyncio
import io

from pypdf import PdfReader
from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking import chunk_pages
from app.config import settings
from app.db import Chunk, Document
from app.embeddings import embed_passages


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    return [(None, data.decode("utf-8", errors="replace"))]


async def ingest(session: AsyncSession, filename: str, data: bytes) -> tuple[Document, int]:
    pages = await asyncio.to_thread(extract_pages, filename, data)
    pieces = chunk_pages(pages, settings.chunk_words, settings.chunk_overlap)
    vectors = await embed_passages([p.text for p in pieces]) if pieces else []

    doc = Document(
        filename=filename,
        chunks=[
            Chunk(text=p.text, page=p.page, position=p.position, embedding=v)
            for p, v in zip(pieces, vectors, strict=True)
        ],
    )
    session.add(doc)
    await session.commit()
    return doc, len(pieces)
