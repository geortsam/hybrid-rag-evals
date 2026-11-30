"""Exception -> HTTP mapping. Clients get a stable error code and the request id; internal
details (endpoints, SQL, stack traces) go to the logs only."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from hybrid_rag.api.schemas import ErrorResponse
from hybrid_rag.api.security import AuthError
from hybrid_rag.ingestion.pipeline import IngestError
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.retrieval.hybrid import RetrievalError
from hybrid_rag.storage.base import StoreError

log = get_logger("hybrid_rag.errors")


def request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "unknown"))


def _response(
    request: Request,
    status: int,
    error: str,
    detail: str | None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(request_id=request_id(request), error=error, detail=detail)
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def describe_failure(exc: Exception) -> tuple[str, str | None]:
    """Error code and client-safe detail for a failure after a stream has started (the
    handlers below do the same for ordinary responses, with a status code)."""
    if isinstance(exc, ProviderError):
        log.warning("upstream.provider_error", provider=exc.provider, error=str(exc))
        return "upstream_model_unavailable", f"provider={exc.provider}"
    if isinstance(exc, RetrievalError):
        log.warning("retrieval.failed", error=str(exc))
        return "retrieval_unavailable", None
    if isinstance(exc, StoreError):
        log.error("store.error", error=str(exc))
        return "store_unavailable", None
    log.error("unhandled_error", error_type=type(exc).__name__, exc_info=exc)
    return "internal_error", None


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthError)
    async def auth_error(request: Request, exc: AuthError) -> JSONResponse:
        log.info("auth.rejected", status=exc.status, error=exc.error)
        return _response(request, exc.status, exc.error, exc.detail, exc.headers)

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError) -> JSONResponse:
        log.warning("upstream.provider_error", provider=exc.provider, error=str(exc))
        return _response(request, 503, "upstream_model_unavailable", f"provider={exc.provider}")

    @app.exception_handler(RetrievalError)
    async def retrieval_error(request: Request, exc: RetrievalError) -> JSONResponse:
        log.warning("retrieval.failed", error=str(exc))
        return _response(request, 503, "retrieval_unavailable", None)

    @app.exception_handler(StoreError)
    async def store_error(request: Request, exc: StoreError) -> JSONResponse:
        log.error("store.error", error=str(exc))
        return _response(request, 503, "store_unavailable", None)

    @app.exception_handler(IngestError)
    async def ingest_error(request: Request, exc: IngestError) -> JSONResponse:
        return _response(request, 422, "invalid_document", str(exc))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", error_type=type(exc).__name__)
        return _response(request, 500, "internal_error", None)
