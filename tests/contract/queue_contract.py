"""Behavioural contract every :class:`JobQueue` backend must satisfy.

Subclass ``QueueContract`` and provide an async ``queue`` fixture yielding an empty queue,
plus an ``advance`` fixture: an async callable that lets ``seconds`` of queue time pass
(moving a fake clock, or really sleeping for a database that uses ``now()``).
"""

import asyncio
from collections.abc import Awaitable, Callable

from hybrid_rag.domain.models import DocumentIn, IngestOutcome
from hybrid_rag.jobs.queue import JobQueue

Advance = Callable[[float], Awaitable[None]]
DOCS = [
    DocumentIn(doc_id="a", title="A", text="Alpha."),
    DocumentIn(doc_id="b", title="B", text="Beta.", trust="community"),
]
OUTCOME = IngestOutcome(doc_id="a", content_sha256="0" * 64, chunk_count=1, status="created")
LEASE = 1.0  # short, so database-backed runs can wait it out


class QueueContract:
    async def test_enqueue_and_get(self, queue: JobQueue) -> None:
        job = await queue.enqueue(
            DOCS, None, max_attempts=3, submitted_by="ci (1a2b3c4d)", tenant="default"
        )
        got = await queue.get(job.job_id)
        assert got is not None and got.status == "queued" and got.attempts == 0
        assert got.documents == tuple(DOCS)  # payload round-trips, trust included
        assert (got.max_attempts, got.submitted_by) == (3, "ci (1a2b3c4d)")
        assert await queue.get("missing") is None

    async def test_claims_are_fifo_and_exclusive(self, queue: JobQueue) -> None:
        first = await queue.enqueue(
            DOCS[:1], None, max_attempts=3, submitted_by=None, tenant="default"
        )
        await asyncio.sleep(0.01)
        second = await queue.enqueue(
            DOCS[1:], None, max_attempts=3, submitted_by=None, tenant="default"
        )
        claimed = await asyncio.gather(*(queue.claim(f"w{i}", LEASE) for i in range(4)))
        ids = [j.job_id for j in claimed if j is not None]
        assert sorted(ids) == sorted([first.job_id, second.job_id])  # each job exactly once
        assert sum(j is None for j in claimed) == 2
        running = await queue.get(first.job_id)
        assert running is not None and running.status == "running" and running.attempts == 1

    async def test_only_the_owner_can_finish(self, queue: JobQueue) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        claimed = await queue.claim("owner", LEASE)
        assert claimed is not None
        assert await queue.succeed(job.job_id, "intruder", [OUTCOME]) is None
        assert not await queue.extend(job.job_id, "intruder", LEASE)
        assert await queue.extend(job.job_id, "owner", LEASE)
        done = await queue.succeed(job.job_id, "owner", [OUTCOME])
        assert done is not None and done.status == "succeeded" and done.result == (OUTCOME,)
        assert done.finished_at is not None and done.locked_by is None
        assert await queue.claim("owner", LEASE) is None

    async def test_retryable_failure_waits_for_its_backoff(
        self, queue: JobQueue, advance: Advance
    ) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        assert await queue.claim("w", LEASE) is not None
        retried = await queue.fail(job.job_id, "w", "ProviderError: down", retry_in_s=1.0)
        assert retried is not None and retried.status == "queued"
        assert retried.last_error == "ProviderError: down"
        assert await queue.claim("w", LEASE) is None  # not due yet
        await advance(1.2)
        again = await queue.claim("w", LEASE)
        assert again is not None and again.attempts == 2

    async def test_permanent_failure_is_dead_lettered_and_can_be_retried(
        self, queue: JobQueue
    ) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        await queue.claim("w", LEASE)
        failed = await queue.fail(job.job_id, "w", "IngestError: empty", retry_in_s=None)
        assert failed is not None and failed.status == "failed" and failed.finished_at
        assert [j.job_id for j in await queue.list("failed")] == [job.job_id]
        assert await queue.retry("missing") is None
        requeued = await queue.retry(job.job_id)
        assert requeued is not None and requeued.status == "queued" and requeued.attempts == 0
        assert await queue.retry(job.job_id) is None  # only failed jobs can be retried
        assert await queue.claim("w", LEASE) is not None

    async def test_an_expired_lease_hands_the_job_over(
        self, queue: JobQueue, advance: Advance
    ) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        assert await queue.claim("crashed", LEASE) is not None
        assert await queue.claim("other", LEASE) is None  # lease still held
        await advance(LEASE + 0.3)
        taken = await queue.claim("other", LEASE)
        assert taken is not None and taken.job_id == job.job_id and taken.attempts == 2
        assert await queue.succeed(job.job_id, "crashed", [OUTCOME]) is None  # lost its lease
        assert await queue.succeed(job.job_id, "other", [OUTCOME]) is not None

    async def test_a_lease_that_expires_on_the_last_attempt_fails_the_job(
        self, queue: JobQueue, advance: Advance
    ) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=1, submitted_by=None, tenant="default")
        assert await queue.claim("crashed", LEASE) is not None
        await advance(LEASE + 0.3)
        assert await queue.claim("other", LEASE) is None
        dead = await queue.get(job.job_id)
        assert dead is not None and dead.status == "failed"
        assert dead.last_error and "lease expired" in dead.last_error

    async def test_list_and_stats(self, queue: JobQueue) -> None:
        a = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        await asyncio.sleep(0.01)
        b = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        assert [j.job_id for j in await queue.list()] == [b.job_id, a.job_id]  # newest first
        assert [j.job_id for j in await queue.list(limit=1)] == [b.job_id]
        stats = await queue.stats()
        assert (stats.queued, stats.running, stats.failed) == (2, 0, 0)
        assert stats.oldest_queued_s is not None and stats.oldest_queued_s >= 0
        await queue.claim("w", LEASE)
        stats = await queue.stats()
        assert (stats.queued, stats.running) == (1, 1)
        empty_failed = await queue.list("failed")
        assert empty_failed == []

    async def test_higher_priority_is_claimed_first(self, queue: JobQueue) -> None:
        low = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        await asyncio.sleep(0.01)
        urgent = await queue.enqueue(
            DOCS, None, max_attempts=3, submitted_by=None, tenant="default", priority=5
        )
        await asyncio.sleep(0.01)
        later = await queue.enqueue(
            DOCS, None, max_attempts=3, submitted_by=None, tenant="default", priority=5
        )
        order = [await queue.claim(f"w{i}", LEASE) for i in range(3)]
        assert [j.job_id for j in order if j] == [urgent.job_id, later.job_id, low.job_id]
        assert [j.priority for j in order if j] == [5, 5, 0]

    async def test_progress_is_recorded_per_document(
        self, queue: JobQueue, advance: Advance
    ) -> None:
        job = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        assert await queue.claim("w", LEASE) is not None
        assert not await queue.record(job.job_id, "intruder", OUTCOME)
        assert await queue.record(job.job_id, "w", OUTCOME)
        running = await queue.get(job.job_id)
        assert running is not None and (running.processed, running.result) == (1, (OUTCOME,))

        # A retry starts counting again; the failed attempt's outcomes are kept until then.
        failed = await queue.fail(job.job_id, "w", "embedding endpoint down", retry_in_s=0.0)
        assert failed is not None and failed.result == (OUTCOME,)
        await advance(0.05)
        again = await queue.claim("w", LEASE)
        assert again is not None and (again.processed, again.result) == (0, None)

    async def test_jobs_are_seen_only_by_their_tenant(self, queue: JobQueue) -> None:
        acme = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="acme")
        mine = await queue.enqueue(DOCS, None, max_attempts=3, submitted_by=None, tenant="default")
        assert (await queue.get(acme.job_id)) == acme  # the operator sees every tenant
        assert (await queue.get(acme.job_id, tenant="acme")) == acme
        assert await queue.get(acme.job_id, tenant="default") is None
        assert [j.job_id for j in await queue.list(tenant="default")] == [mine.job_id]
        assert {j.job_id for j in await queue.list()} == {acme.job_id, mine.job_id}
        claimed = await queue.claim("w", LEASE)
        assert claimed is not None and claimed.tenant == "acme"
