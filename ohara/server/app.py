import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ohara import build_ingestion_pipeline, build_query_pipeline
from ohara.config import SUPPORTED_EXTENSIONS, OharaConfig
from ohara.store.sqlite_index import SQLiteDocIndex
from ohara.sync import FolderSync

logger = logging.getLogger(__name__)

_config: OharaConfig = None
_query_pipeline = None
_doc_index: SQLiteDocIndex = None
_folder_sync: FolderSync | None = None


async def _sync_loop(sync: FolderSync, interval: int) -> None:
    """First pass at startup, then every `interval` seconds (interval 0 = startup only)."""
    while True:
        try:
            await asyncio.to_thread(sync.sync)
        except Exception:
            logger.exception("Folder sync pass failed")
        if interval <= 0:
            return
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _query_pipeline, _doc_index, _folder_sync
    _config = OharaConfig.from_env()
    os.makedirs(_config.chroma_persist_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(_config.sqlite_path)), exist_ok=True)
    _doc_index = SQLiteDocIndex(db_path=_config.sqlite_path)
    _query_pipeline = build_query_pipeline(_config)

    task = None
    if _config.docs_dirs:
        ingestion = build_ingestion_pipeline(
            _config,
            embedder=_query_pipeline.retrieval.embedder,
            store=_query_pipeline.retrieval.store,
            doc_index=_doc_index,
        )
        _folder_sync = FolderSync(_config.docs_dirs, SUPPORTED_EXTENSIONS, ingestion)
        task = asyncio.create_task(_sync_loop(_folder_sync, _config.sync_interval_seconds))
    else:
        logger.warning("OHARA_DOCS_DIRS is not set: folder sync is off")

    yield

    if task is not None:
        task.cancel()


app = FastAPI(title="Ohara", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from ohara.server.routes import health, ingest, query, documents, sync  # noqa: E402
app.include_router(health.router)
app.include_router(ingest.router, prefix="/api")
app.include_router(query.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(sync.router, prefix="/api")


@app.get("/")
async def root():
    return {"name": "ohara", "version": app.version, "docs": "/docs"}


def get_config() -> OharaConfig:
    return _config


def get_query_pipeline():
    return _query_pipeline


def get_doc_index() -> SQLiteDocIndex:
    return _doc_index


def get_folder_sync() -> FolderSync | None:
    return _folder_sync


def main():
    import uvicorn
    config = OharaConfig.from_env()
    uvicorn.run("ohara.server.app:app", host=config.server_host, port=config.server_port, reload=False)
