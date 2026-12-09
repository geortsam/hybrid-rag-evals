"""API key authentication, scope checks and per-key rate limiting, as FastAPI dependencies.

Keys are read from ``Authorization: Bearer <key>`` or ``X-API-Key``. A missing, malformed,
unknown or revoked key is a 401; a valid key without the route's scope is a 403; a key over
its rate is a 429 with ``Retry-After``. Successful responses carry ``X-RateLimit-Limit`` and
``X-RateLimit-Remaining``. The key itself is never logged: the access log records the key's
name and prefix.

With ``public_query`` on, a request without a key may use the query routes as ``public``,
limited per client address; presenting a key, even a bad one, always takes the key path.

Every principal belongs to one tenant: a key to the tenant it was created for, callers
without a key (auth off, or public) to the default tenant. Routes pass the principal's
tenant to every read and write, so a key never sees another tenant's documents or jobs.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Request, Response

from hybrid_rag.api.container import Container
from hybrid_rag.api.deps import get_container
from hybrid_rag.auth.keys import ApiKeyRecord, Scope, matches, prefix_of
from hybrid_rag.domain.models import DEFAULT_TENANT

_TOUCH_EVERY_S = 60.0


class AuthError(Exception):
    def __init__(
        self, status: int, error: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.error = error
        self.detail = detail
        self.headers = headers or {}


@dataclass(frozen=True, slots=True)
class Principal:
    name: str
    prefix: str | None  # None when auth is disabled
    scopes: tuple[Scope, ...]
    tenant: str = DEFAULT_TENANT

    @property
    def label(self) -> str:
        """How logs and job records name the caller: never the key itself."""
        return f"{self.name} ({self.prefix})" if self.prefix else self.name


ANONYMOUS = Principal(name="anonymous", prefix=None, scopes=("admin",))
PUBLIC = Principal(name="public", prefix=None, scopes=("query",))


def client_address(request: Request, header: str | None) -> str:
    """The caller's address: from ``header`` when a trusted proxy sets it, else the socket."""
    if header:
        first = request.headers.get(header, "").split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def _presented_key(request: Request) -> str | None:
    auth = request.headers.get("authorization")
    if auth:
        scheme, _, value = auth.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    header = request.headers.get("x-api-key")
    return header.strip() if header else None


def _unauthorized(detail: str) -> AuthError:
    return AuthError(401, "unauthorized", detail, {"WWW-Authenticate": 'Bearer realm="hybrid-rag"'})


async def _authenticate(request: Request, c: Container) -> ApiKeyRecord:
    key = _presented_key(request)
    if key is None:
        raise _unauthorized("an API key is required (Authorization: Bearer <key>)")
    prefix = prefix_of(key)
    record = await c.keys.get_by_prefix(prefix) if prefix else None
    if record is None or not matches(key, record):
        raise _unauthorized("invalid API key")
    if record.revoked_at is not None:
        raise _unauthorized("API key has been revoked")
    return record


def require(scope: Scope) -> Callable[..., Awaitable[Principal]]:
    """Dependency for a route that needs ``scope``; returns who is calling."""

    async def dependency(
        request: Request,
        response: Response,
        c: Annotated[Container, Depends(get_container)],
    ) -> Principal:
        auth = c.settings.auth
        if not auth.enabled:
            return ANONYMOUS
        if auth.public_query and scope == "query" and _presented_key(request) is None:
            request.state.principal = PUBLIC.name
            address = client_address(request, auth.client_ip_header)
            await _rate_limit(c, f"address:{address}", auth.public_requests_per_minute, response)
            return PUBLIC
        record = await _authenticate(request, c)
        request.state.principal = f"{record.name} ({record.prefix})"
        request.state.tenant = record.tenant
        if not record.allows(scope):
            raise AuthError(403, "forbidden", f"this key lacks the {scope!r} scope")
        await _rate_limit(
            c, record.key_id, record.rate_limit_per_minute or auth.requests_per_minute, response
        )
        await _touch(c, record)
        return Principal(
            name=record.name, prefix=record.prefix, scopes=record.scopes, tenant=record.tenant
        )

    return dependency


async def _rate_limit(c: Container, bucket: str, per_minute: int, response: Response) -> None:
    decision = await c.limiter.check(bucket, per_minute)
    limit_headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
    }
    if not decision.allowed:
        raise AuthError(
            429,
            "rate_limited",
            f"rate limit of {decision.limit} requests per minute exceeded",
            {**limit_headers, "Retry-After": str(decision.retry_after_s)},
        )
    response.headers.update(limit_headers)


async def _touch(c: Container, record: ApiKeyRecord) -> None:
    """Record last use, at most once a minute per key, so auth costs no write per request."""
    now = datetime.now(UTC)
    last = c.key_touches.get(record.key_id)
    if last is not None and (now - last).total_seconds() < _TOUCH_EVERY_S:
        return
    c.key_touches[record.key_id] = now
    await c.keys.touch(record.key_id, now)


QueryScope = Annotated[Principal, Depends(require("query"))]
IngestScope = Annotated[Principal, Depends(require("ingest"))]
