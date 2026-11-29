"""Queued ingestion over HTTP: 202 + job, polling, the in-process worker, auth."""

import time

import httpx
import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.auth.keys import generate_key
from hybrid_rag.auth.store import InMemoryKeyStore
from hybrid_rag.config import Settings
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

pytestmark = pytest.mark.integration

DOCS = {"documents": [d.model_dump(mode="json") for d in CORPUS]}
QUESTION = {"question": "When are refunds issued to the payment method?"}


def settings(**extra: object) -> Settings:
    return Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
            **extra,
        }
    )


def container(s: Settings, **kw: object) -> Container:
    return Container.assemble(
        s,
        store=InMemoryChunkStore(DIMS),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
        **kw,  # type: ignore[arg-type]
    )


def client(c: Container) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(container=c))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_ingest_is_queued_and_a_worker_completes_it() -> None:
    c = container(settings())
    async with client(c) as http:
        r = await http.post("/v1/ingest", json=DOCS)
        assert r.status_code == 202
        job = r.json()
        assert job["status"] == "queued" and r.headers["location"] == job["status_url"]
        assert job["document_ids"] == [d.doc_id for d in CORPUS] and job["result"] is None

        assert (await http.get(job["status_url"])).json()["status"] == "queued"
        assert (await http.post("/v1/query", json=QUESTION)).json()["answer"]["abstained"]

        assert await c.worker().run_once() is not None
        done = (await http.get(job["status_url"])).json()
        assert done["status"] == "succeeded" and done["attempts"] == 1
        assert {o["status"] for o in done["result"]} == {"created"}
        assert done["finished_at"] and done["next_attempt_at"] is None

        answer = (await http.post("/v1/query", json=QUESTION)).json()["answer"]
        assert not answer["abstained"]
        listed = (await http.get("/v1/jobs", params={"status": "succeeded"})).json()["jobs"]
        assert [j["job_id"] for j in listed] == [job["job_id"]]
        assert (await http.get("/v1/jobs", params={"status": "failed"})).json() == {"jobs": []}
        assert (await http.get("/v1/jobs/nope")).status_code == 404
        assert (await http.get("/v1/jobs", params={"status": "bogus"})).status_code == 422


async def test_wait_true_ingests_within_the_request() -> None:
    c = container(settings())
    async with client(c) as http:
        r = await http.post("/v1/ingest", params={"wait": "true"}, json=DOCS)
        assert r.status_code == 200
        assert {d["status"] for d in r.json()["documents"]} == {"created"}
        assert await c.jobs.list() == []  # nothing was queued


async def test_readiness_reports_queue_depth() -> None:
    c = container(settings())
    async with client(c) as http:
        await http.post("/v1/ingest", json=DOCS)
        ready = (await http.get("/readyz")).json()
        assert ready["ingest_queue"]["queued"] == 1
        assert ready["ingest_queue"]["oldest_queued_s"] is not None


async def test_jobs_need_the_ingest_scope_and_record_who_submitted() -> None:
    writer = generate_key("loader", ("ingest",))
    reader = generate_key("app", ("query",))
    keys = InMemoryKeyStore([writer.record, reader.record])
    c = container(settings(auth={"enabled": True}), keys=keys)
    async with client(c) as http:
        as_writer = {"Authorization": f"Bearer {writer.key}"}
        as_reader = {"Authorization": f"Bearer {reader.key}"}
        r = await http.post("/v1/ingest", json=DOCS, headers=as_writer)
        assert r.status_code == 202
        job = r.json()
        assert job["submitted_by"] == f"loader ({writer.record.prefix})"
        assert writer.key not in r.text
        assert (await http.get(job["status_url"], headers=as_reader)).status_code == 403
        assert (await http.get(job["status_url"], headers=as_writer)).status_code == 200
        assert (await http.post("/v1/ingest", json=DOCS, headers=as_reader)).status_code == 403


def test_the_api_process_runs_its_own_worker() -> None:
    """With the real lifespan (TestClient runs it), queued jobs drain without a CLI worker."""
    s = settings(ingest={"api_worker": True, "poll_interval_s": 0.02})
    with TestClient(create_app(container=container(s))) as http:
        job = http.post("/v1/ingest", json=DOCS).json()
        status = job["status"]
        deadline = time.monotonic() + 5.0
        while status != "succeeded" and time.monotonic() < deadline:
            time.sleep(0.02)
            status = http.get(job["status_url"]).json()["status"]
        assert status == "succeeded"
        assert not http.post("/v1/query", json=QUESTION).json()["answer"]["abstained"]
