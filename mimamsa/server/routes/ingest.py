from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

_SUPPORTED_EXTENSIONS = [
    ".txt", ".md",
    ".pdf",
    ".docx",
    ".xlsx", ".csv",
    ".pptx",
    ".epub",
    ".html", ".htm",
]


class IngestRequest(BaseModel):
    path: str
    extensions: list[str] = _SUPPORTED_EXTENSIONS
    force_reindex: bool = False


class IngestResponse(BaseModel):
    status: str
    indexed: int
    skipped: int
    errors: list


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    from mimamsa.server.app import get_config, get_query_pipeline
    from mimamsa.sources.local import LocalFileSystemSource
    from mimamsa.converters import build_default_registry
    from mimamsa.chunker.recursive import RecursiveTextChunker
    from mimamsa.pipeline.ingest import IngestionPipeline

    if not Path(request.path).is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Path does not exist or is not a directory: {request.path}",
        )

    try:
        config = get_config()
        query_pipeline = get_query_pipeline()

        source = LocalFileSystemSource(root_path=request.path, extensions=request.extensions)
        ingest_pipeline = IngestionPipeline(
            source=source,
            converter_registry=build_default_registry(),
            chunker=RecursiveTextChunker(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            ),
            embedder=query_pipeline.retrieval.embedder,
            store=query_pipeline.retrieval.store,
        )
        stats = ingest_pipeline.run(force_reindex=request.force_reindex)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        status="completed",
        indexed=stats.indexed,
        skipped=stats.skipped,
        errors=[{"path": e[0], "error": e[1]} for e in stats.errors],
    )
