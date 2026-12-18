import httpx
from fastapi import APIRouter

router = APIRouter()


@router.get("/api/health")
async def health():
    return {"status": "ok", "service": "mimamsa"}


@router.get("/api/health/ollama")
async def ollama_health():
    try:
        from mimamsa.server.app import get_config
        config = get_config()
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{config.ollama_base_url}/api/tags", timeout=5.0)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
        return {"status": "ok", "models": models}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
