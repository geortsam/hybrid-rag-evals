"""FastAPI application factory.

uvicorn hybrid_rag.api.app:create_app --factory      (Linux / Docker)
hybrid-rag serve                                     (any OS; selector loop on Windows)
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from hybrid_rag import __version__
from hybrid_rag.api.container import Container
from hybrid_rag.api.errors import register_error_handlers
from hybrid_rag.api.middleware import RequestContextMiddleware
from hybrid_rag.api.routes import documents, health, jobs, query
from hybrid_rag.api.routes.ui import mount_ui
from hybrid_rag.config import Settings
from hybrid_rag.ingestion.loaders import load_paths
from hybrid_rag.observability.logging import configure_logging, get_logger


def create_app(
    settings: Settings | None = None,
    container: Container | None = None,
    *,
    preload: Sequence[Path] = (),
) -> FastAPI:
    """Build the app. Pass ``container`` to inject pre-built components (tests, evals).

    ``preload``: files or directories to ingest at startup, before serving. Meant for demos
    on the in-memory store, which starts empty in every process.
    """
    settings = settings or (container.settings if container else Settings())
    configure_logging(settings.log_level, json=settings.log_json)
    log = get_logger("hybrid_rag.app")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = getattr(app.state, "container", None) is None
        if owned:
            app.state.container = await Container.build(settings)
        c: Container = app.state.container
        if preload:
            outcomes = await c.ingestion.ingest(load_paths(preload))
            log.info(
                "app.preloaded",
                documents=len(outcomes),
                chunks=sum(o.chunk_count for o in outcomes),
            )
        stop = asyncio.Event()
        worker_task = (
            asyncio.create_task(c.worker().run(stop)) if settings.ingest.api_worker else None
        )
        log.info(
            "app.started",
            version=__version__,
            store=settings.store.backend,
            embedding_models=[e.spec.describe() for e in c.spaces.embedders],
            llm_model=c.llm.model,
            reranker=c.reranker.name if c.reranker else None,
            api_worker=worker_task is not None,
        )
        try:
            yield
        finally:
            if worker_task is not None:
                stop.set()
                await worker_task  # finishes the job in hand; its lease covers a hard kill
            if owned:
                await c.aclose()
            log.info("app.stopped")

    app = FastAPI(
        title="Hybrid RAG",
        version=__version__,
        description="Hybrid retrieval with grounded, verified citations.",
        lifespan=lifespan,
    )
    if container is not None:
        app.state.container = container
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(jobs.router)
    if settings.ui.enabled:
        mount_ui(app, settings)
    return app
