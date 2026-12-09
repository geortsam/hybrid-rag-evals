"""The in-memory queue (contract), the ingest worker, and retry backoff."""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from hybrid_rag.config import IngestSettings
from hybrid_rag.domain.models import ChunkingConfig, DocumentIn
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.jobs.queue import InMemoryJobQueue
from hybrid_rag.jobs.worker import IngestWorker, backoff_s
from hybrid_rag.providers.base import Embeddings
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import DIMS
from tests.contract.queue_contract import Advance, QueueContract

CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
DOCS = [DocumentIn(doc_id="billing", title="Billing", text="Refunds take 10 business days.")]


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


class TestInMemoryQueue(QueueContract):
    @pytest.fixture
    def clock(self) -> FakeClock:
        return FakeClock()

    @pytest.fixture
    def queue(self, clock: FakeClock) -> InMemoryJobQueue:
        return InMemoryJobQueue(clock=clock)

    @pytest.fixture
    def advance(self, clock: FakeClock) -> Advance:
        async def move(seconds: float) -> None:
            clock.now += timedelta(seconds=seconds)

        return move


def settings(**kw: object) -> IngestSettings:
    return IngestSettings.model_validate({"retry_base_s": 2.0, "retry_max_s": 30.0, **kw})


def test_backoff_doubles_caps_and_jitters() -> None:
    s = settings()
    assert [backoff_s(n, s, lambda: 1.0) for n in (1, 2, 3, 4, 5, 6)] == [2, 4, 8, 16, 30, 30]
    assert backoff_s(3, s, lambda: 0.5) == 4.0


def worker_for(
    queue: InMemoryJobQueue, embedder: HashingEmbedder, **kw: object
) -> tuple[IngestWorker, InMemoryChunkStore]:
    store = InMemoryChunkStore()
    pipeline = IngestionPipeline(store, embedder, CHUNKING)
    return IngestWorker(queue, pipeline, settings(**kw), worker_id="w1", jitter=lambda: 1.0), store


async def test_worker_ingests_and_records_outcomes() -> None:
    queue = InMemoryJobQueue()
    w, store = worker_for(queue, HashingEmbedder(DIMS))
    job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by="ci", tenant="default")
    assert await w.run_once() is not None
    done = await queue.get(job.job_id)
    assert done is not None and done.status == "succeeded" and done.attempts == 1
    assert done.result is not None and [o.status for o in done.result] == ["created"]
    assert await store.count_chunks() > 0
    assert await w.run_once() is None  # nothing left


async def test_transient_failures_are_retried_after_backoff() -> None:
    clock = FakeClock()
    queue = InMemoryJobQueue(clock=clock)
    embedder = HashingEmbedder(DIMS)
    w, _ = worker_for(queue, embedder)
    job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
    embedder.fail_next = True  # one embedding outage
    first = await w.run_once()
    assert first is not None and first.status == "queued" and first.attempts == 1
    assert first.last_error and first.last_error.startswith("ProviderError")
    assert first.run_after == clock.now + timedelta(seconds=2)
    assert await w.run_once() is None  # backing off
    clock.now += timedelta(seconds=2)
    second = await w.run_once()
    assert second is not None and second.status == "succeeded" and second.attempts == 2
    assert (await queue.get(job.job_id)) == second


async def test_bad_input_fails_at_once_without_retrying() -> None:
    queue = InMemoryJobQueue()
    w, _ = worker_for(queue, HashingEmbedder(DIMS))
    blank = DocumentIn(doc_id="blank", title="Blank", text="   \n  ")
    await queue.enqueue([blank], None, max_attempts=5, submitted_by=None, tenant="default")
    failed = await w.run_once()
    assert failed is not None and failed.status == "failed" and failed.attempts == 1
    assert failed.last_error and failed.last_error.startswith("IngestError")


class AlwaysDown(HashingEmbedder):
    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        self.fail_next = True
        return await super().embed_documents(texts)


async def test_attempts_run_out_into_the_dead_letter_list() -> None:
    clock = FakeClock()
    queue = InMemoryJobQueue(clock=clock)
    w, _ = worker_for(queue, AlwaysDown(DIMS))
    job = await queue.enqueue(DOCS, None, max_attempts=2, submitted_by=None, tenant="default")
    await w.run_once()
    clock.now += timedelta(seconds=60)
    final = await w.run_once()
    assert final is not None and final.status == "failed" and final.attempts == 2
    assert [j.job_id for j in await queue.list("failed")] == [job.job_id]


class SlowEmbedder(HashingEmbedder):
    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        await asyncio.sleep(0.2)
        return await super().embed_documents(texts)


async def test_heartbeat_keeps_the_lease_while_working() -> None:
    queue = InMemoryJobQueue()  # real clock: the lease is shorter than the work
    w, _ = worker_for(queue, SlowEmbedder(DIMS), lease_s=5.0)
    w.settings = w.settings.model_copy(update={"lease_s": 0.09})  # beat every 0.03 s
    job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
    stolen = asyncio.create_task(_try_to_steal(queue, job.job_id))
    done = await w.run_once()
    assert done is not None and done.status == "succeeded" and done.attempts == 1
    assert await stolen is False


async def _try_to_steal(queue: InMemoryJobQueue, job_id: str) -> bool:
    for _ in range(8):
        await asyncio.sleep(0.025)
        taken = await queue.claim("thief", 1.0)
        if taken is not None:
            return True
    return False


async def test_run_drains_the_queue_until_stopped() -> None:
    queue = InMemoryJobQueue()
    w, store = worker_for(queue, HashingEmbedder(DIMS), poll_interval_s=0.01)
    other = DocumentIn(doc_id="errors", title="Errors", text="ORB-4012 means expired.")
    jobs = [
        await queue.enqueue([d], None, max_attempts=3, submitted_by=None, tenant="default")
        for d in (*DOCS, other)
    ]
    stop = asyncio.Event()
    task = asyncio.create_task(w.run(stop))
    for _ in range(100):
        states = [await queue.get(j.job_id) for j in jobs]
        if all(s is not None and s.status == "succeeded" for s in states):
            break
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(task, timeout=1.0)
    assert await store.get_document("billing", tenant="default") is not None
    assert await store.get_document("errors", tenant="default") is not None


class SnoopingEmbedder(HashingEmbedder):
    """Reads the job's progress each time a document is embedded."""

    def __init__(self, queue: InMemoryJobQueue) -> None:
        super().__init__(DIMS)
        self.queue = queue
        self.seen: list[int] = []

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        jobs = await self.queue.list()
        self.seen.append(jobs[0].processed)
        return await super().embed_documents(texts)


async def test_progress_is_visible_while_a_job_runs() -> None:
    queue = InMemoryJobQueue()
    embedder = SnoopingEmbedder(queue)
    w, store = worker_for(queue, embedder)
    docs = [
        DocumentIn(doc_id=f"d{i}", title=f"D{i}", text=f"Document number {i}.") for i in range(3)
    ]
    job = await queue.enqueue(docs, None, max_attempts=3, submitted_by=None, tenant="acme")
    done = await w.run_once()
    assert embedder.seen == [0, 1, 2]  # each document is recorded before the next starts
    assert done is not None and done.processed == 3 and done.result is not None
    assert [o.doc_id for o in done.result] == ["d0", "d1", "d2"]
    # Ingested into the job's tenant, not the default one.
    assert await store.count_chunks(tenant="acme") == 3
    assert await store.count_chunks(tenant="default") == 0
    assert (await queue.get(job.job_id, tenant="acme")) == done
