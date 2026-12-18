"""
Example: ingest a local folder and print stats.
Usage: python examples/ingest_local.py /path/to/your/docs
"""
import sys
from ohara import build_ingestion_pipeline
from ohara.config import OharaConfig
from ohara.sources.local import LocalFileSystemSource

if len(sys.argv) < 2:
    print("Usage: python examples/ingest_local.py <folder_path>")
    sys.exit(1)

folder = sys.argv[1]
config = OharaConfig.from_env()

source = LocalFileSystemSource(folder, extensions=[".txt", ".md", ".pdf", ".docx", ".xlsx", ".csv"])
pipeline = build_ingestion_pipeline(config, source)

print(f"Ingesting {folder}…")
stats = pipeline.run()
print(f"Done — Indexed: {stats.indexed}, Skipped: {stats.skipped}, Errors: {len(stats.errors)}")
for path, err in stats.errors:
    print(f"  ERROR: {path}: {err}")
