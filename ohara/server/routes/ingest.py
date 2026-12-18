import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ohara.config import SUPPORTED_EXTENSIONS

router = APIRouter()


class IngestRequest(BaseModel):
    path: str
    extensions: list[str] = SUPPORTED_EXTENSIONS
    force_reindex: bool = False


class IngestResponse(BaseModel):
    status: str
    indexed: int
    skipped: int
    errors: list


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    One-off ingest of a folder. Adds new documents only; it never deletes.
    For folders you want kept in sync (edits, moves, deletes), use OHARA_DOCS_DIRS.
    """
    from ohara import build_ingestion_pipeline
    from ohara.server.app import get_config, get_doc_index, get_query_pipeline
    from ohara.sources.local import LocalFileSystemSource
    from ohara.sync import write_lock

    if not Path(request.path).is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Path does not exist or is not a directory: {request.path}",
        )

    query_pipeline = get_query_pipeline()
    pipeline = build_ingestion_pipeline(
        get_config(),
        source=LocalFileSystemSource(root_path=request.path, extensions=request.extensions),
        embedder=query_pipeline.retrieval.embedder,
        store=query_pipeline.retrieval.store,
        doc_index=get_doc_index(),
    )

    def _run():
        with write_lock:
            return pipeline.run(force_reindex=request.force_reindex)

    try:
        stats = await asyncio.to_thread(_run)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        status="completed",
        indexed=stats.indexed,
        skipped=stats.skipped,
        errors=[{"path": e[0], "error": e[1]} for e in stats.errors],
    )
