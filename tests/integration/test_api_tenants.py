"""Tenant isolation over HTTP: a key sees and changes only its own tenant's documents and jobs."""

from collections.abc import AsyncIterator

import httpx
import pytest

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.auth.keys import generate_key
from hybrid_rag.auth.store import InMemoryKeyStore
from hybrid_rag.config import Settings
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import DIMS, PRICING_FILE

pytestmark = pytest.mark.integration

ACME_DOC = {
    "doc_id": "refunds",
    "title": "Acme refunds",
    "text": "# Refunds\n\nAcme refunds are issued within 3 business days to the original card.",
}
GLOBEX_DOC = {
    "doc_id": "refunds",
    "title": "Globex refunds",
    "text": "# Refunds\n\nGlobex refunds take 30 days and are paid as store credit only.",
}
QUESTION = {"question": "How are refunds issued?", "include_trace": False}
Http = tuple[httpx.AsyncClient, dict[str, dict[str, str]]]  # client, headers per tenant


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
async def http() -> AsyncIterator[Http]:
    made = {
        "acme": generate_key("acme-admin", ("admin",), tenant="acme"),
        "globex": generate_key("globex-admin", ("admin",), tenant="globex"),
        "default": generate_key("default-admin", ("admin",)),
    }
    settings = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
            "auth": {"enabled": True, "requests_per_minute": 600, "burst": 100},
            "ingest": {"api_worker": False},
        }
    )
    container = Container.assemble(
        settings,
        store=InMemoryChunkStore(),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
        keys=InMemoryKeyStore([k.record for k in made.values()]),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        keys = {name: bearer(k.key) for name, k in made.items()}
        for tenant, body in (("acme", ACME_DOC), ("globex", GLOBEX_DOC)):
            r = await client.post(
                "/v1/ingest?wait=true", json={"documents": [body]}, headers=keys[tenant]
            )
            assert r.status_code == 200, r.text
            assert r.json()["documents"][0]["status"] == "created"  # same id, no collision
        yield client, keys


async def test_each_tenant_is_answered_from_its_own_documents(
    http: Http,
) -> None:
    client, keys = http
    for tenant, own, other in (
        ("acme", "3 business days", "store credit"),
        ("globex", "store credit", "3 business days"),
    ):
        r = await client.post("/v1/query", json=QUESTION, headers=keys[tenant])
        assert r.status_code == 200, r.text
        body = r.json()
        assert not body["answer"]["abstained"]
        assert own in body["answer"]["text"] and other not in r.text
        assert {s["title"] for s in body["sources"]} == {f"{tenant.title()} refunds"}

        streamed = await client.post("/v1/query/stream", json=QUESTION, headers=keys[tenant])
        assert own in streamed.text and other not in streamed.text

        found = await client.post(
            "/v1/retrieve", json={"question": QUESTION["question"]}, headers=keys[tenant]
        )
        assert found.json()["query"]["tenant"] == tenant
        assert other not in found.text

    # The default tenant has no documents at all.
    r = await client.post("/v1/query", json=QUESTION, headers=keys["default"])
    assert r.json()["answer"]["abstained"] is True
    assert r.json()["sources"] == []


async def test_documents_of_another_tenant_cannot_be_read_or_deleted(
    http: Http,
) -> None:
    client, keys = http
    acme = await client.get("/v1/documents/refunds", headers=keys["acme"])
    assert acme.status_code == 200 and acme.json()["title"] == "Acme refunds"
    assert acme.json()["tenant"] == "acme"
    assert (await client.get("/v1/documents/refunds", headers=keys["default"])).status_code == 404

    assert (await client.delete("/v1/documents/refunds", headers=keys["globex"])).status_code == 204
    assert (await client.get("/v1/documents/refunds", headers=keys["globex"])).status_code == 404
    still = await client.get("/v1/documents/refunds", headers=keys["acme"])
    assert still.status_code == 200 and still.json()["title"] == "Acme refunds"


async def test_jobs_of_another_tenant_are_invisible(
    http: Http,
) -> None:
    client, keys = http
    queued = await client.post(
        "/v1/ingest", json={"documents": [ACME_DOC], "priority": 3}, headers=keys["acme"]
    )
    assert queued.status_code == 202, queued.text
    job = queued.json()
    assert job["priority"] == 3 and job["progress"] == {"done": 0, "total": 1}
    assert (await client.get(job["status_url"], headers=keys["acme"])).status_code == 200
    assert (await client.get(job["status_url"], headers=keys["globex"])).status_code == 404
    listed = await client.get("/v1/jobs", headers=keys["globex"])
    assert listed.json()["jobs"] == []
    mine = await client.get("/v1/jobs", headers=keys["acme"])
    assert [j["job_id"] for j in mine.json()["jobs"]] == [job["job_id"]]


async def test_priority_outside_the_range_is_rejected(
    http: Http,
) -> None:
    client, keys = http
    r = await client.post(
        "/v1/ingest", json={"documents": [ACME_DOC], "priority": 11}, headers=keys["acme"]
    )
    assert r.status_code == 422
