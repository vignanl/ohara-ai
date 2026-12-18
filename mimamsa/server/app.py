import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from mimamsa.config import MimamsaConfig
from mimamsa import build_query_pipeline
from mimamsa.store.sqlite_index import SQLiteDocIndex

_config: MimamsaConfig = None
_query_pipeline = None
_doc_index: SQLiteDocIndex = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _query_pipeline, _doc_index
    _config = MimamsaConfig.from_env()
    os.makedirs(_config.chroma_persist_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(_config.sqlite_path)), exist_ok=True)
    _doc_index = SQLiteDocIndex(db_path=_config.sqlite_path)
    _query_pipeline = build_query_pipeline(_config)
    yield


app = FastAPI(title="Mimamsa", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from mimamsa.server.routes import health, ingest, query, documents
app.include_router(health.router)
app.include_router(ingest.router, prefix="/api")
app.include_router(query.router, prefix="/api")
app.include_router(documents.router, prefix="/api")

_static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/", StaticFiles(directory=_static_dir, html=True), name="static")


def get_config() -> MimamsaConfig:
    return _config


def get_query_pipeline():
    return _query_pipeline


def get_doc_index() -> SQLiteDocIndex:
    return _doc_index


def main():
    import uvicorn
    config = MimamsaConfig.from_env()
    uvicorn.run("mimamsa.server.app:app", host=config.server_host, port=config.server_port, reload=False)
