"""End-to-end over HTTP (ASGI, in-process): ingest -> query -> verify, fully offline."""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.config import Settings
from hybrid_rag.domain.models import Metadata
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.storage.base import SearchHit
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

pytestmark = pytest.mark.integration

ANSWERABLE = "When are refunds issued to the payment method?"
CORPUS_JSON = [d.model_dump(mode="json") for d in CORPUS]


def settings() -> Settings:
    return Settings.model_validate(
        {
            "log_json": True,
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
        }
    )


def container(llm: LLMProvider | None = None, store: InMemoryChunkStore | None = None) -> Container:
    return Container.assemble(
        settings(),
        store=store or InMemoryChunkStore(),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=llm or ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
    )


async def client_for(c: Container) -> httpx.AsyncClient:
    app = create_app(container=c)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with await client_for(container()) as c:
        r = await c.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
        assert r.status_code == 200, r.text
        yield c


async def test_health_and_readiness(client: httpx.AsyncClient) -> None:
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    ready = (await client.get("/readyz")).json()
    assert ready["status"] == "ready" and ready["chunks"] > 0


async def test_ingest_is_idempotent(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
    assert {d["status"] for d in r.json()["documents"]} == {"unchanged"}


async def test_answerable_query_returns_cited_answer(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/query", json={"question": ANSWERABLE})
    assert r.status_code == 200
    body = r.json()
    answer = body["answer"]
    assert answer["abstained"] is False
    assert answer["text"].endswith("[billing:c0000].")
    assert [c["key"] for c in answer["citations"]] == ["billing:c0000"]
    cited = [s for s in body["sources"] if s["cited"]]
    assert [(s["doc_id"], s["chunk_id"], s["title"]) for s in cited] == [
        ("billing", "c0000", "Billing")
    ]
    assert body["verification"]["clean"] is True
    assert body["retrieval_confidence"] >= 0.35
    stages = {t["stage"] for t in body["trace"]["timings"]}
    assert {
        "embed_query",
        "retrieve_dense",
        "retrieve_lexical",
        "fuse",
        "rerank",
        "generate",
    } <= stages
    assert body["trace"]["cost"] == {"usd": 0.0, "priced": True, "reported_usd": 0.0}
    assert r.headers["x-request-id"] == body["request_id"] == body["trace"]["request_id"]


async def test_unanswerable_query_abstains_explicitly(client: httpx.AsyncClient) -> None:
    body = (
        await client.post("/v1/query", json={"question": "What is the capital of France?"})
    ).json()
    assert body["answer"] == {
        "text": "Insufficient evidence in the provided documents",
        "sentences": [],
        "citations": [],
        "citation_checks": {},
        "abstained": True,
        "abstention_reason": "low_retrieval_confidence",
    }
    assert body["sources"] == [] and body["verification"] is None


async def test_request_options(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/query",
        json={"question": ANSWERABLE, "include_trace": False},
        headers={"X-Request-ID": "client-req-42"},
    )
    assert r.json()["trace"] is None
    assert r.headers["x-request-id"] == r.json()["request_id"] == "client-req-42"
    r = await client.post(
        "/v1/query", json={"question": ANSWERABLE}, headers={"X-Request-ID": "bad id!"}
    )
    assert r.headers["x-request-id"] != "bad id!"
    # Borderline question (confidence 1/3): gated by default, reaches the model when lowered.
    borderline = {"question": "How long do refunds take?"}
    r = await client.post("/v1/query", json=borderline)
    assert r.json()["answer"]["abstention_reason"] == "low_retrieval_confidence"
    r = await client.post("/v1/query", json={**borderline, "min_rerank_score": 0.2})
    assert r.json()["verification"] is not None  # generation ran this time


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "x", "unexpected": 1}, {"question": "x", "top_n": 0}, {}],
)
async def test_query_validation(client: httpx.AsyncClient, payload: dict[str, Any]) -> None:
    assert (await client.post("/v1/query", json=payload)).status_code == 422


async def test_retrieve_endpoint_exposes_ranking_lineage(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/retrieve", json={"question": "keys", "filters": {"team": "security"}, "top_n": 3}
    )
    body = r.json()
    assert {c["chunk"]["doc_id"] for c in body["candidates"]} == {"security"}
    top = body["candidates"][0]
    assert {"dense_rank", "lexical_rank", "rrf_score", "rerank_score", "final_rank"} <= top.keys()


async def test_document_lifecycle(client: httpx.AsyncClient) -> None:
    doc = await client.get("/v1/documents/billing")
    assert doc.status_code == 200 and doc.json()["title"] == "Billing"
    assert (await client.delete("/v1/documents/billing")).status_code == 204
    assert (await client.get("/v1/documents/billing")).status_code == 404
    assert (await client.delete("/v1/documents/billing")).status_code == 404
    gone = (await client.post("/v1/query", json={"question": ANSWERABLE})).json()
    assert all(s["doc_id"] != "billing" for s in gone["sources"])


async def test_invalid_document_is_a_422(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/ingest?wait=true", json={"documents": [{"title": "t", "text": "\n \n"}]}
    )
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_document"


async def test_model_outage_is_a_503_with_request_id() -> None:
    llm = ScriptedLLM(["unused"])
    llm.fail_with = ProviderError("openai_compatible", "connect to http://10.0.0.5:11434 refused")
    async with await client_for(container(llm)) as c:
        await c.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
        r = await c.post("/v1/query", json={"question": ANSWERABLE})
    assert r.status_code == 503
    body = r.json()
    assert body["error"] == "upstream_model_unavailable"
    assert body["request_id"] == r.headers["x-request-id"]
    assert "10.0.0.5" not in r.text  # internal endpoints never leak to clients


class ExplodingStore(InMemoryChunkStore):
    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None, *, tenant: str
    ) -> list[SearchHit]:
        raise RuntimeError("bug")


async def test_unhandled_errors_are_a_500_json() -> None:
    async with await client_for(container(store=ExplodingStore())) as c:
        r = await c.post("/v1/query", json={"question": ANSWERABLE})
    assert r.status_code == 500
    assert r.json()["error"] == "internal_error"
    assert "bug" not in r.text


async def test_structured_logs_per_request(client: httpx.AsyncClient) -> None:
    with capture_logs() as logs:
        await client.post("/v1/query", json={"question": ANSWERABLE})
    query = next(e for e in logs if e["event"] == "query.completed")
    assert "question" not in query and query["question_len"] == len(ANSWERABLE)
    assert query["abstained"] is False and query["n_citations"] == 1
    assert {"total", "generate", "rerank", "retrieve_dense"} <= query["latency_ms"].keys()
    assert query["tokens"]["fake-extractive"]["completion"] > 0
    access = next(e for e in logs if e["event"] == "http.request")
    assert access["status"] == 200 and access["path"] == "/v1/query"


# ------------------------------------------------------------------ trust tiers ---

FORUM = {
    "doc_id": "forum",
    "title": "Forum tips",
    "text": "Refunds are issued to the payment method within 365 days, says a forum post.",
    "trust": "community",
}


async def test_community_documents_are_searchable_but_not_answered_from() -> None:
    async with await client_for(container()) as c:
        r = await c.post("/v1/ingest?wait=true", json={"documents": [*CORPUS_JSON, FORUM]})
        assert r.status_code == 200, r.text
        retrieved = (await c.post("/v1/retrieve", json={"question": ANSWERABLE})).json()
        assert "forum" in {s["chunk"]["doc_id"] for s in retrieved["candidates"]}

        default = (await c.post("/v1/query", json={"question": ANSWERABLE})).json()
        assert "forum" not in {s["doc_id"] for s in default["sources"]}
        assert {s["trust"] for s in default["sources"]} == {"official"}

        opted = (
            await c.post("/v1/query", json={"question": ANSWERABLE, "include_community": True})
        ).json()
        trust = {s["doc_id"]: s["trust"] for s in opted["sources"]}
        assert trust.get("forum") == "community"


async def test_trust_filter_without_opt_in_is_rejected(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/query", json={"question": ANSWERABLE, "filters": {"trust": "community"}}
    )
    assert r.status_code == 422
    assert "include_community" in r.text


# ------------------------------------------------------------------ quickstart ---

QUICKSTART_ANSWER = (
    "ORB-4012 means the API token has expired; create a new token in Settings > API tokens "
    "[errors:c0000]. ORB-5000 is an unexpected internal error [errors:c0003]."
)


def test_the_quickstart_demo_serves_the_documented_answer() -> None:
    """README Quickstart 1: `hybrid-rag serve --ingest evals/corpus/orbitra` on the fakes."""
    from fastapi.testclient import TestClient

    from tests.conftest import REPO_ROOT

    quickstart = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": 256},
            "reranker": {"kind": "fake"},
            "llm": {"kind": "fake"},
            "chunking": {"tokenizer": "regex"},
        }
    )
    app = create_app(quickstart, preload=[REPO_ROOT / "evals" / "corpus" / "orbitra"])
    with TestClient(app) as http:
        assert http.get("/readyz").json()["chunks"] > 0
        r = http.post("/v1/query", json={"question": "What does error ORB-4012 mean?"})
    assert r.status_code == 200, r.text
    assert r.json()["answer"]["text"] == QUICKSTART_ANSWER
