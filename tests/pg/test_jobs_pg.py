"""The Postgres ingest queue: the shared contract, concurrency, constraints and the CLI."""

import asyncio
import json
from collections.abc import AsyncIterator

import psycopg
import pytest
from typer.testing import CliRunner

from hybrid_rag._async import run
from hybrid_rag.cli import app
from hybrid_rag.domain.models import DocumentIn
from hybrid_rag.jobs.queue import PostgresJobQueue
from tests.conftest import DIMS
from tests.contract.queue_contract import Advance, QueueContract
from tests.pg.conftest import EMBED_MODEL

pytestmark = pytest.mark.pg


class TestPostgresQueue(QueueContract):
    @pytest.fixture
    async def queue(self, migrated_url: str) -> AsyncIterator[PostgresJobQueue]:
        q = await PostgresJobQueue.connect(migrated_url, max_size=6)
        try:
            yield q
        finally:
            await q.close()

    @pytest.fixture
    def advance(self) -> Advance:
        async def wait(seconds: float) -> None:  # leases and backoff use the database clock
            await asyncio.sleep(seconds)

        return wait


async def test_many_workers_never_share_a_job(migrated_url: str) -> None:
    q = await PostgresJobQueue.connect(migrated_url, max_size=10)
    try:
        doc = DocumentIn(doc_id="d", title="D", text="x")
        jobs = [
            await q.enqueue([doc], None, max_attempts=3, submitted_by=None, tenant="default")
            for _ in range(6)
        ]
        claimed = await asyncio.gather(*(q.claim(f"w{i}", 30.0) for i in range(10)))
        got = [j.job_id for j in claimed if j is not None]
        assert sorted(got) == sorted(j.job_id for j in jobs)
    finally:
        await q.close()


async def test_running_jobs_must_hold_a_lease(migrated_url: str) -> None:
    async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            await conn.execute(
                "INSERT INTO ingest_jobs (job_id, status, payload, max_attempts, tenant) "
                "VALUES ('x', 'running', '{}'::jsonb, 3, 'default')"
            )


def test_cli_worker_and_jobs_commands(migrated_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "HRAG_STORE__BACKEND": "postgres",
        "HRAG_DATABASE__URL": migrated_url,
        "HRAG_EMBEDDING__KIND": "fake",
        "HRAG_EMBEDDING__MODEL": EMBED_MODEL,
        "HRAG_EMBEDDING__DIMENSIONS": str(DIMS),
        "HRAG_RERANKER__KIND": "fake",
        "HRAG_LLM__KIND": "fake",
        "HRAG_CHUNKING__TOKENIZER": "regex",
        "HRAG_LOG_JSON": "false",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    async def enqueue() -> str:
        q = await PostgresJobQueue.connect(migrated_url, max_size=1)
        try:
            doc = DocumentIn(doc_id="billing", title="Billing", text="Refunds take 10 days.")
            job = await q.enqueue(
                [doc], None, max_attempts=3, submitted_by="test", tenant="default"
            )
            return job.job_id
        finally:
            await q.close()

    job_id = run(enqueue())  # selector loop, so the async driver also works on Windows
    runner = CliRunner()
    once = runner.invoke(app, ["worker", "--once"])
    assert once.exit_code == 0, once.output
    assert json.loads(once.stdout.strip().splitlines()[-1])["status"] == "succeeded"
    empty = runner.invoke(app, ["worker", "--once"])
    assert json.loads(empty.stdout.strip().splitlines()[-1]) == {"job": None}

    listed = runner.invoke(app, ["jobs", "list", "--status", "succeeded"])
    assert [json.loads(line)["job_id"] for line in listed.stdout.strip().splitlines()] == [job_id]
    shown = runner.invoke(app, ["jobs", "show", job_id])
    assert shown.exit_code == 0 and json.loads(shown.stdout)["result"][0]["doc_id"] == "billing"
    assert runner.invoke(app, ["jobs", "retry", job_id]).exit_code == 1  # it did not fail
    assert runner.invoke(app, ["jobs", "list", "--status", "bogus"]).exit_code != 0
