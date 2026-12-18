import asyncio

from fastapi import APIRouter, HTTPException

router = APIRouter()


def _require_sync():
    from ohara.server.app import get_folder_sync
    sync = get_folder_sync()
    if sync is None:
        raise HTTPException(status_code=409, detail="Folder sync is off: set OHARA_DOCS_DIRS")
    return sync


@router.get("/sync")
async def sync_status():
    """Configured folders and the result of the last sync pass."""
    from ohara.server.app import get_config
    sync = _require_sync()
    return {
        "folders": [str(r) for r in sync.roots],
        "interval_seconds": get_config().sync_interval_seconds,
        "running": sync.running,
        "last": sync.last_stats.as_dict() if sync.last_stats else None,
    }


@router.post("/sync")
async def run_sync(rehash: bool = False):
    """Run a sync pass now. rehash=true re-reads every file instead of trusting size/mtime."""
    sync = _require_sync()
    stats = await asyncio.to_thread(sync.sync, rehash)
    return stats.as_dict()
