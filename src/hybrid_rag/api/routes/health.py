from fastapi import APIRouter
from fastapi.responses import JSONResponse

from hybrid_rag.api.deps import ContainerDep

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness: the process is serving requests."""
    return {"status": "ok"}


@router.get("/readyz", response_model=None)
async def readyz(c: ContainerDep) -> dict[str, object] | JSONResponse:
    """Readiness: the store answers queries. Also reports the ingest queue's depth."""
    try:
        chunks = await c.store.count_chunks()
        queue = await c.jobs.stats()
    except Exception as exc:
        return JSONResponse({"status": "unavailable", "error": type(exc).__name__}, 503)
    return {
        "status": "ready",
        "chunks": chunks,
        "store": c.settings.store.backend,
        "ingest_queue": queue.model_dump(),
    }
