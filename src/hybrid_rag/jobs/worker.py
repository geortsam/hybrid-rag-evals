"""The ingest worker: claim a job, run it through the pipeline, record the outcome.

Failures are sorted by whether retrying can help:
- ``IngestError`` (empty or invalid documents) fails the job at once: the same input will
  fail the same way.
- Anything else (an embedding endpoint down, the database unavailable, a bug that may be
  transient) is retried with capped exponential backoff and jitter, until the job's
  attempts run out.

While a job runs, a heartbeat renews its lease every third of the lease time, and each
document's outcome is recorded on the job as soon as it is done. If the lease is lost (the
worker stalled past it and another took the job over), the result is dropped: the other
worker's run is the one that counts.
"""

import asyncio
import contextlib
import os
import random
import socket
from collections.abc import Callable

from hybrid_rag.config import IngestSettings
from hybrid_rag.domain.models import IngestOutcome
from hybrid_rag.ingestion.pipeline import IngestError, IngestionPipeline
from hybrid_rag.jobs.queue import IngestJob, JobQueue
from hybrid_rag.observability.logging import get_logger

log = get_logger("hybrid_rag.worker")


def default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{random.randrange(16**4):04x}"


def backoff_s(attempt: int, settings: IngestSettings, jitter: Callable[[], float]) -> float:
    """Delay before retry number ``attempt`` (1-based): base * 2^(attempt-1), capped, jittered."""
    delay = min(settings.retry_max_s, settings.retry_base_s * 2.0 ** (attempt - 1))
    return round(float(delay * jitter()), 3)


class IngestWorker:
    def __init__(
        self,
        queue: JobQueue,
        pipeline: IngestionPipeline,
        settings: IngestSettings,
        *,
        worker_id: str | None = None,
        jitter: Callable[[], float] = lambda: random.uniform(0.5, 1.0),
    ) -> None:
        self.queue = queue
        self.pipeline = pipeline
        self.settings = settings
        self.worker_id = worker_id or default_worker_id()
        self._jitter = jitter

    async def run_once(self) -> IngestJob | None:
        """Process at most one job. Returns its final state, or None if nothing was ready."""
        job = await self.queue.claim(self.worker_id, self.settings.lease_s)
        if job is None:
            return None
        log.info(
            "job.started",
            job_id=job.job_id,
            attempt=job.attempts,
            documents=len(job.documents),
            priority=job.priority,
            tenant=job.tenant,
        )
        heartbeat = asyncio.create_task(self._heartbeat(job.job_id))

        async def record(done: int, outcome: IngestOutcome) -> None:
            await self.queue.record(job.job_id, self.worker_id, outcome)

        try:
            outcomes = await self.pipeline.ingest(
                list(job.documents), job.chunking, tenant=job.tenant, on_progress=record
            )
        except IngestError as exc:
            return await self._finish_failed(job, f"IngestError: {exc}", retry=False)
        except Exception as exc:  # retry anything that is not the input's fault
            return await self._finish_failed(job, f"{type(exc).__name__}: {exc}", retry=True)
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
        done = await self.queue.succeed(job.job_id, self.worker_id, outcomes)
        if done is None:
            log.warning("job.lease_lost", job_id=job.job_id)
            return await self.queue.get(job.job_id)
        log.info(
            "job.succeeded",
            job_id=job.job_id,
            attempt=job.attempts,
            created=sum(o.status == "created" for o in outcomes),
            updated=sum(o.status == "updated" for o in outcomes),
            unchanged=sum(o.status == "unchanged" for o in outcomes),
        )
        return done

    async def _finish_failed(self, job: IngestJob, error: str, *, retry: bool) -> IngestJob | None:
        final = not retry or job.attempts >= job.max_attempts
        delay = None if final else backoff_s(job.attempts, self.settings, self._jitter)
        updated = await self.queue.fail(job.job_id, self.worker_id, error[:2000], delay)
        if updated is None:
            log.warning("job.lease_lost", job_id=job.job_id)
            return await self.queue.get(job.job_id)
        if final:
            log.error("job.failed", job_id=job.job_id, attempts=job.attempts, error=error[:500])
        else:
            log.warning(
                "job.retry_scheduled",
                job_id=job.job_id,
                attempt=job.attempts,
                retry_in_s=delay,
                error=error[:500],
            )
        return updated

    async def _heartbeat(self, job_id: str) -> None:
        every = self.settings.lease_s / 3
        while True:
            await asyncio.sleep(every)
            if not await self.queue.extend(job_id, self.worker_id, self.settings.lease_s):
                log.warning("job.lease_lost", job_id=job_id)
                return

    async def run(self, stop: asyncio.Event) -> None:
        """Drain the queue until ``stop`` is set, sleeping between polls when it is empty."""
        log.info("worker.started", worker_id=self.worker_id)
        while not stop.is_set():
            try:
                job = await self.run_once()
            except Exception:  # never let one bad poll kill the worker
                log.exception("worker.poll_failed")
                job = None
            if job is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self.settings.poll_interval_s)
        log.info("worker.stopped", worker_id=self.worker_id)
