from fastapi import APIRouter
from fastapi.responses import JSONResponse

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.spaces.router import NoEmbedderError

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness: the process is serving requests."""
    return {"status": "ok"}


@router.get("/readyz", response_model=None)
async def readyz(c: ContainerDep) -> dict[str, object] | JSONResponse:
    """Readiness: the store answers, and this process can embed queries for the active
    embedding space. Also reports the ingest queue's depth."""
    try:
        chunks = await c.store.count_chunks()
        queue = await c.jobs.stats()
        space, _ = await c.spaces.active()
    except NoEmbedderError as exc:
        # Taking this replica out of rotation beats serving BM25-only answers from it.
        return JSONResponse(
            {"status": "unavailable", "error": "no_embedder_for_active_space", "detail": str(exc)},
            503,
        )
    except Exception as exc:
        return JSONResponse({"status": "unavailable", "error": type(exc).__name__}, 503)
    return {
        "status": "ready",
        "chunks": chunks,
        "store": c.settings.store.backend,
        "embedding_space": {
            "space_id": space.space_id,
            "model": space.model,
            "dimensions": space.dimensions,
        },
        "ingest_queue": queue.model_dump(),
    }
