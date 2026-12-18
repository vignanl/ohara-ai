"""
Example: ingest a local folder and print stats.
Usage: python examples/ingest_local.py /path/to/your/docs
"""
import sys
from mimamsa.config import MimamsaConfig
from mimamsa import build_embedder
from mimamsa.sources.local import LocalFileSystemSource
from mimamsa.loaders.registry import LoaderRegistry
from mimamsa.chunker.recursive import RecursiveTextChunker
from mimamsa.store.chroma import ChromaVectorStore
from mimamsa.pipeline.ingest import IngestionPipeline

if len(sys.argv) < 2:
    print("Usage: python examples/ingest_local.py <folder_path>")
    sys.exit(1)

folder = sys.argv[1]
config = MimamsaConfig.from_env()

source = LocalFileSystemSource(folder, extensions=[".txt", ".md", ".pdf"])
embedder = build_embedder(config)
store = ChromaVectorStore(persist_dir=config.chroma_persist_dir)

pipeline = IngestionPipeline(
    source=source,
    loader_registry=LoaderRegistry.default(),
    chunker=RecursiveTextChunker(config.chunk_size, config.chunk_overlap),
    embedder=embedder,
    store=store,
)

print(f"Ingesting {folder}…")
stats = pipeline.run()
print(f"Done — Indexed: {stats.indexed}, Skipped: {stats.skipped}, Errors: {len(stats.errors)}")
for path, err in stats.errors:
    print(f"  ERROR: {path}: {err}")
