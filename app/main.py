from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import SessionLocal, init_db
from app.ingest import ingest
from app.search import Hit, Mode, search


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await init_db()
    yield


app = FastAPI(title="DocQA Platform", lifespan=lifespan)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(5, ge=1, le=50)
    mode: Mode = "hybrid"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile, session: AsyncSession = Depends(get_session)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    doc, n_chunks = await ingest(session, file.filename or "upload.txt", data)
    return {"id": doc.id, "filename": doc.filename, "chunks": n_chunks}


@app.post("/search")
async def search_endpoint(req: SearchRequest, session: AsyncSession = Depends(get_session)) -> list[Hit]:
    return await search(session, req.query, req.k, req.mode)
