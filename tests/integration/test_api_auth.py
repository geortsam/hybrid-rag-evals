"""API keys, scopes and rate limits over HTTP (ASGI, in-process)."""

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.auth.keys import generate_key
from hybrid_rag.auth.ratelimit import TokenBucketLimiter
from hybrid_rag.auth.store import InMemoryKeyStore
from hybrid_rag.config import Settings
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

pytestmark = pytest.mark.integration

QUESTION = {"question": "When are refunds issued to the payment method?"}
DOCS = {"documents": [d.model_dump(mode="json") for d in CORPUS]}


@dataclass
class Keys:
    reader: str
    writer: str
    admin: str
    revoked: str
    slow: str


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
async def setup() -> AsyncIterator[tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock]]:
    made = {
        "reader": generate_key("reader", ("query",)),
        "writer": generate_key("writer", ("ingest",)),
        "admin": generate_key("admin", ("admin",)),
        "revoked": generate_key("revoked", ("admin",)),
        "slow": generate_key("slow", ("query",), rate_limit_per_minute=2),
    }
    store = InMemoryKeyStore([k.record for k in made.values()])
    await store.revoke(made["revoked"].record.key_id)
    clock = Clock()
    settings = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
            "auth": {"enabled": True, "requests_per_minute": 600, "burst": 50},
        }
    )
    container = Container.assemble(
        settings,
        store=InMemoryChunkStore(),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
        keys=store,
        limiter=TokenBucketLimiter(burst=50, clock=clock),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        keys = Keys(**{name: k.key for name, k in made.items()})
        r = await client.post("/v1/ingest?wait=true", json=DOCS, headers=bearer(keys.admin))
        assert r.status_code == 200, r.text
        yield client, keys, store, clock


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def test_health_checks_need_no_key(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, *_ = setup
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/readyz")).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer hrag_00000000_" + "a" * 43},  # well-formed, unknown
        {"Authorization": "Bearer not-a-key"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
    ],
)
async def test_missing_or_invalid_keys_are_401(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock], headers: dict[str, str]
) -> None:
    client, *_ = setup
    r = await client.post("/v1/query", json=QUESTION, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer")
    body = r.json()
    assert body["error"] == "unauthorized" and body["request_id"]


async def test_a_tampered_key_with_a_real_prefix_is_rejected(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, *_ = setup
    tampered = keys.reader[:-1] + ("A" if keys.reader[-1] != "A" else "B")
    r = await client.post("/v1/query", json=QUESTION, headers=bearer(tampered))
    assert r.status_code == 401


async def test_revoked_keys_are_401(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, *_ = setup
    r = await client.post("/v1/query", json=QUESTION, headers=bearer(keys.revoked))
    assert r.status_code == 401 and "revoked" in r.json()["detail"]


async def test_scopes_gate_routes(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, *_ = setup
    ok = await client.post("/v1/query", json=QUESTION, headers=bearer(keys.reader))
    assert ok.status_code == 200
    assert ok.headers["x-ratelimit-limit"] == "600"
    assert int(ok.headers["x-ratelimit-remaining"]) >= 0
    assert (
        await client.post("/v1/retrieve", json=QUESTION, headers=bearer(keys.reader))
    ).status_code == 200
    assert (
        await client.get("/v1/documents/billing", headers=bearer(keys.reader))
    ).status_code == 200

    denied = await client.post("/v1/ingest?wait=true", json=DOCS, headers=bearer(keys.reader))
    assert denied.status_code == 403 and denied.json()["error"] == "forbidden"
    assert (
        await client.delete("/v1/documents/billing", headers=bearer(keys.reader))
    ).status_code == 403

    assert (
        await client.post("/v1/ingest?wait=true", json=DOCS, headers=bearer(keys.writer))
    ).status_code == 200
    assert (
        await client.post("/v1/query", json=QUESTION, headers=bearer(keys.writer))
    ).status_code == 403

    admin = {"X-API-Key": keys.admin}  # the alternative header works too
    assert (await client.post("/v1/query", json=QUESTION, headers=admin)).status_code == 200
    assert (await client.delete("/v1/documents/billing", headers=admin)).status_code == 204


async def test_rate_limits_are_per_key(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, _, clock = setup
    codes = [
        (await client.post("/v1/query", json=QUESTION, headers=bearer(keys.slow))).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]
    limited = await client.post("/v1/query", json=QUESTION, headers=bearer(keys.slow))
    assert limited.status_code == 429
    assert limited.json()["error"] == "rate_limited"
    assert limited.headers["retry-after"] == "30"  # 2 per minute: one token every 30 s
    assert limited.headers["x-ratelimit-limit"] == "2"
    # Another key is unaffected, and the slow key recovers once its bucket refills.
    assert (
        await client.post("/v1/query", json=QUESTION, headers=bearer(keys.reader))
    ).status_code == 200
    clock.t += 30.0
    assert (
        await client.post("/v1/query", json=QUESTION, headers=bearer(keys.slow))
    ).status_code == 200


async def test_logs_name_the_key_but_never_contain_it(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, store, _ = setup
    with capture_logs() as events:
        await client.post("/v1/query", json=QUESTION, headers=bearer(keys.reader))
        await client.post("/v1/query", json=QUESTION, headers=bearer(keys.reader))
    access = [e for e in events if e["event"] == "http.request"]
    prefix = keys.reader.split("_")[1]
    assert access and all(e["api_key"] == f"reader ({prefix})" for e in access)
    assert keys.reader not in repr(events)
    record = await store.get_by_prefix(prefix)
    assert record is not None and record.last_used_at is not None


async def test_streaming_queries_need_the_query_scope_and_count_against_the_limit(
    setup: tuple[httpx.AsyncClient, Keys, InMemoryKeyStore, Clock],
) -> None:
    client, keys, _, _ = setup
    missing = await client.post("/v1/query/stream", json=QUESTION)
    assert missing.status_code == 401 and missing.headers["www-authenticate"].startswith("Bearer")
    denied = await client.post("/v1/query/stream", json=QUESTION, headers=bearer(keys.writer))
    assert denied.status_code == 403
    ok = await client.post("/v1/query/stream", json=QUESTION, headers=bearer(keys.reader))
    assert ok.status_code == 200 and ok.headers["content-type"].startswith("text/event-stream")
    assert "x-ratelimit-remaining" in ok.headers
    for _ in range(2):
        await client.post("/v1/query/stream", json=QUESTION, headers=bearer(keys.slow))
    limited = await client.post("/v1/query/stream", json=QUESTION, headers=bearer(keys.slow))
    assert limited.status_code == 429 and "retry-after" in limited.headers


# ------------------------------------------------------------------ public questions ---


@pytest.fixture
async def public() -> AsyncIterator[tuple[httpx.AsyncClient, str, Clock]]:
    """Auth on, questions open to callers without a key: 3 per minute per address."""
    admin = generate_key("admin", ("admin",))
    clock = Clock()
    settings = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
            "auth": {
                "enabled": True,
                "requests_per_minute": 600,
                "burst": 50,
                "public_query": True,
                "public_requests_per_minute": 3,
                "client_ip_header": "x-real-ip",
            },
        }
    )
    container = Container.assemble(
        settings,
        store=InMemoryChunkStore(),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
        keys=InMemoryKeyStore([admin.record]),
        limiter=TokenBucketLimiter(burst=50, clock=clock),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/v1/ingest?wait=true", json=DOCS, headers=bearer(admin.key))
        assert r.status_code == 200, r.text
        yield client, admin.key, clock


def at(address: str) -> dict[str, str]:
    return {"x-real-ip": address}


async def test_anyone_can_ask_within_a_limit_per_address(
    public: tuple[httpx.AsyncClient, str, Clock],
) -> None:
    client, _, clock = public
    with capture_logs() as events:
        first = await client.post("/v1/query", json=QUESTION, headers=at("203.0.113.1"))
    assert first.status_code == 200 and first.json()["answer"]["citations"]
    assert first.headers["x-ratelimit-limit"] == "3"
    assert {e["api_key"] for e in events if e["event"] == "http.request"} == {"public"}
    stream = await client.post("/v1/query/stream", json=QUESTION, headers=at("203.0.113.1"))
    assert stream.status_code == 200  # streaming counts against the same limit
    retrieve = await client.post("/v1/retrieve", json=QUESTION, headers=at("203.0.113.1"))
    assert retrieve.status_code == 200
    limited = await client.post("/v1/query", json=QUESTION, headers=at("203.0.113.1"))
    assert limited.status_code == 429 and limited.headers["retry-after"] == "20"
    # Each address has its own limit; behind a proxy list, the first entry is the caller.
    other = await client.post("/v1/query", json=QUESTION, headers=at("198.51.100.7, 10.0.0.1"))
    assert other.status_code == 200
    clock.t += 20.0
    again = await client.post("/v1/query", json=QUESTION, headers=at("203.0.113.1"))
    assert again.status_code == 200


async def test_without_a_key_nothing_can_be_changed(
    public: tuple[httpx.AsyncClient, str, Clock],
) -> None:
    client, admin, _ = public
    assert (await client.post("/v1/ingest?wait=true", json=DOCS)).status_code == 401
    assert (await client.delete("/v1/documents/billing")).status_code == 401
    assert (await client.get("/v1/jobs")).status_code == 401
    assert (await client.get("/v1/documents/billing")).status_code == 200  # reading is a query
    # A key, even a bad one, is checked as a key rather than ignored.
    bad = await client.post("/v1/query", json=QUESTION, headers=bearer("hrag_nope"))
    assert bad.status_code == 401
    keyed = await client.post("/v1/query", json=QUESTION, headers=bearer(admin))
    assert keyed.status_code == 200 and keyed.headers["x-ratelimit-limit"] == "600"
    assert (await client.delete("/v1/documents/billing", headers=bearer(admin))).status_code == 204
