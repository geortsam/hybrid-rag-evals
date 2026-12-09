"""Ingest jobs and the queues that hold them.

A job moves ``queued -> running -> succeeded``, or back to ``queued`` with a later
``run_after`` when an attempt fails for a reason worth retrying, or to ``failed`` when it
cannot succeed (bad input) or has used all its attempts. Failed jobs are kept, as a
dead-letter list to inspect and re-queue (``hybrid-rag jobs retry``).

Claiming takes a **lease**: the worker owns the job until ``locked_until`` and renews the
lease while it works. If a worker dies, its lease runs out and another worker claims the job.
Every claim counts as an attempt, so a job that keeps killing its worker still ends up failed
instead of looping forever. Re-running a batch is safe: ingestion skips unchanged documents
by fingerprint.

Ready jobs are claimed by **priority** (higher first), then by when they became due. While a
job runs, the worker records each document's outcome as it finishes (``result`` grows and
``processed`` counts up), so a client can watch a large batch go through; a new attempt
starts the count again. A failed job keeps the outcomes of its last attempt.

Each job belongs to its submitter's tenant and is ingested into it; ``get`` and ``list``
filter by tenant when given one.
"""

import asyncio
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from hybrid_rag.domain.models import (
    DEFAULT_TENANT,
    ChunkingConfig,
    DocumentIn,
    IngestOutcome,
    TenantId,
)

JobStatus = Literal["queued", "running", "succeeded", "failed"]
STATUSES: tuple[JobStatus, ...] = ("queued", "running", "succeeded", "failed")
MIN_PRIORITY, MAX_PRIORITY = -10, 10


class IngestJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    status: JobStatus
    documents: tuple[DocumentIn, ...]
    chunking: ChunkingConfig | None = None
    attempts: int = Field(ge=0, description="Claims so far, including one in progress.")
    max_attempts: int = Field(ge=1)
    run_after: datetime
    locked_by: str | None = None
    locked_until: datetime | None = None
    result: tuple[IngestOutcome, ...] | None = Field(
        default=None,
        description="Outcomes so far while running; all of them once succeeded; those of the "
        "last attempt once failed.",
    )
    processed: int = Field(default=0, ge=0, description="Documents done in this attempt.")
    priority: int = Field(default=0, ge=MIN_PRIORITY, le=MAX_PRIORITY)
    tenant: TenantId = DEFAULT_TENANT
    last_error: str | None = None
    submitted_by: str | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None


class QueueStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    queued: int
    running: int
    failed: int
    oldest_queued_s: float | None = Field(description="Age of the oldest job still waiting.")


class JobQueue(Protocol):
    async def enqueue(
        self,
        documents: Sequence[DocumentIn],
        chunking: ChunkingConfig | None,
        *,
        max_attempts: int,
        submitted_by: str | None,
        tenant: str,
        priority: int = 0,
    ) -> IngestJob: ...

    async def get(self, job_id: str, *, tenant: str | None = None) -> IngestJob | None:
        """The job, or None if it does not exist or belongs to another ``tenant``."""
        ...

    async def claim(self, worker_id: str, lease_s: float) -> IngestJob | None:
        """Take the next ready job (queued and due, or running with an expired lease): the
        highest priority first, then the one due longest. Resets its progress."""
        ...

    async def extend(self, job_id: str, worker_id: str, lease_s: float) -> bool:
        """Renew the lease; False if this worker no longer owns the job."""
        ...

    async def record(self, job_id: str, worker_id: str, outcome: IngestOutcome) -> bool:
        """Add one finished document's outcome; False if this worker no longer owns the job."""
        ...

    async def succeed(
        self, job_id: str, worker_id: str, result: Sequence[IngestOutcome]
    ) -> IngestJob | None: ...

    async def fail(
        self, job_id: str, worker_id: str, error: str, retry_in_s: float | None
    ) -> IngestJob | None:
        """Record a failed attempt: re-queue after ``retry_in_s``, or fail for good if None."""
        ...

    async def retry(self, job_id: str) -> IngestJob | None:
        """Re-queue a failed job now, with a fresh set of attempts."""
        ...

    async def list(
        self, status: JobStatus | None = None, limit: int = 50, *, tenant: str | None = None
    ) -> list[IngestJob]:
        """Newest first; only ``tenant``'s jobs when given."""
        ...

    async def stats(self) -> QueueStats: ...

    async def close(self) -> None: ...


def _utcnow() -> datetime:
    return datetime.now(UTC)


class InMemoryJobQueue:
    """Same semantics as Postgres, for tests and single-process deployments."""

    def __init__(self, clock: Any = _utcnow) -> None:
        self._jobs: dict[str, IngestJob] = {}
        self._seq: dict[str, int] = {}  # insertion order: breaks ties between equal timestamps
        self._lock = asyncio.Lock()
        self._clock = clock

    async def enqueue(
        self,
        documents: Sequence[DocumentIn],
        chunking: ChunkingConfig | None,
        *,
        max_attempts: int,
        submitted_by: str | None,
        tenant: str,
        priority: int = 0,
    ) -> IngestJob:
        now = self._clock()
        job = IngestJob(
            job_id=uuid.uuid4().hex,
            status="queued",
            documents=tuple(documents),
            chunking=chunking,
            attempts=0,
            max_attempts=max_attempts,
            run_after=now,
            priority=priority,
            tenant=tenant,
            submitted_by=submitted_by,
            created_at=now,
            updated_at=now,
        )
        async with self._lock:
            self._jobs[job.job_id] = job
            self._seq[job.job_id] = len(self._seq)
        return job

    async def get(self, job_id: str, *, tenant: str | None = None) -> IngestJob | None:
        job = self._jobs.get(job_id)
        return job if job is not None and tenant in (None, job.tenant) else None

    def _update(self, job: IngestJob, **changes: Any) -> IngestJob:
        updated = job.model_copy(update={"updated_at": self._clock(), **changes})
        self._jobs[job.job_id] = updated
        return updated

    async def claim(self, worker_id: str, lease_s: float) -> IngestJob | None:
        async with self._lock:
            now = self._clock()
            for job in list(self._jobs.values()):  # retire jobs whose last lease ran out
                expired = job.status == "running" and job.locked_until and job.locked_until < now
                if expired and job.attempts >= job.max_attempts:
                    self._update(
                        job,
                        status="failed",
                        locked_by=None,
                        locked_until=None,
                        last_error="lease expired on the final attempt",
                        finished_at=now,
                    )
            ready = [
                j
                for j in self._jobs.values()
                if (j.status == "queued" and j.run_after <= now)
                or (j.status == "running" and j.locked_until is not None and j.locked_until < now)
            ]
            if not ready:
                return None
            job = min(
                ready,
                key=lambda j: (-j.priority, j.run_after, j.created_at, self._seq[j.job_id]),
            )
            return self._update(
                job,
                status="running",
                locked_by=worker_id,
                locked_until=now + timedelta(seconds=lease_s),
                attempts=job.attempts + 1,
                result=None,
                processed=0,
            )

    def _owned(self, job_id: str, worker_id: str) -> IngestJob | None:
        job = self._jobs.get(job_id)
        if job is None or job.status != "running" or job.locked_by != worker_id:
            return None
        return job

    async def extend(self, job_id: str, worker_id: str, lease_s: float) -> bool:
        async with self._lock:
            job = self._owned(job_id, worker_id)
            if job is None:
                return False
            self._update(job, locked_until=self._clock() + timedelta(seconds=lease_s))
            return True

    async def record(self, job_id: str, worker_id: str, outcome: IngestOutcome) -> bool:
        async with self._lock:
            job = self._owned(job_id, worker_id)
            if job is None:
                return False
            self._update(job, result=(*(job.result or ()), outcome), processed=job.processed + 1)
            return True

    async def succeed(
        self, job_id: str, worker_id: str, result: Sequence[IngestOutcome]
    ) -> IngestJob | None:
        async with self._lock:
            job = self._owned(job_id, worker_id)
            if job is None:
                return None
            return self._update(
                job,
                status="succeeded",
                result=tuple(result),
                locked_by=None,
                locked_until=None,
                last_error=None,
                finished_at=self._clock(),
            )

    async def fail(
        self, job_id: str, worker_id: str, error: str, retry_in_s: float | None
    ) -> IngestJob | None:
        async with self._lock:
            job = self._owned(job_id, worker_id)
            if job is None:
                return None
            now = self._clock()
            if retry_in_s is None:
                return self._update(
                    job,
                    status="failed",
                    last_error=error,
                    locked_by=None,
                    locked_until=None,
                    finished_at=now,
                )
            return self._update(
                job,
                status="queued",
                last_error=error,
                locked_by=None,
                locked_until=None,
                run_after=now + timedelta(seconds=retry_in_s),
            )

    async def retry(self, job_id: str) -> IngestJob | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "failed":
                return None
            return self._update(
                job, status="queued", attempts=0, run_after=self._clock(), finished_at=None
            )

    async def list(
        self, status: JobStatus | None = None, limit: int = 50, *, tenant: str | None = None
    ) -> list[IngestJob]:
        jobs = [
            j
            for j in self._jobs.values()
            if status in (None, j.status) and tenant in (None, j.tenant)
        ]
        return sorted(jobs, key=lambda j: (j.created_at, self._seq[j.job_id]), reverse=True)[:limit]

    async def stats(self) -> QueueStats:
        now = self._clock()
        queued = [j for j in self._jobs.values() if j.status == "queued"]
        return QueueStats(
            queued=len(queued),
            running=sum(1 for j in self._jobs.values() if j.status == "running"),
            failed=sum(1 for j in self._jobs.values() if j.status == "failed"),
            oldest_queued_s=(
                round((now - min(j.created_at for j in queued)).total_seconds(), 3)
                if queued
                else None
            ),
        )

    async def close(self) -> None:
        return None


_COLS = (
    "job_id, status, payload, attempts, max_attempts, run_after, locked_by, locked_until, "
    "result, last_error, submitted_by, created_at, updated_at, finished_at, processed, "
    "priority, tenant"
)


def _job(row: Sequence[Any]) -> IngestJob:
    payload = row[2]
    return IngestJob(
        job_id=row[0],
        status=row[1],
        documents=tuple(DocumentIn.model_validate(d) for d in payload["documents"]),
        chunking=ChunkingConfig.model_validate(payload["chunking"])
        if payload["chunking"]
        else None,
        attempts=row[3],
        max_attempts=row[4],
        run_after=row[5],
        locked_by=row[6],
        locked_until=row[7],
        result=tuple(IngestOutcome.model_validate(o) for o in row[8])
        if row[8] is not None
        else None,
        last_error=row[9],
        submitted_by=row[10],
        created_at=row[11],
        updated_at=row[12],
        finished_at=row[13],
        processed=row[14],
        priority=row[15],
        tenant=row[16],
    )


class PostgresJobQueue:
    """``ingest_jobs`` (migration 0004). Claims use ``FOR UPDATE SKIP LOCKED``, so any number
    of workers can poll concurrently without taking the same job; leases use the database
    clock, so workers on different machines agree on when one has expired."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @classmethod
    async def connect(cls, url: str, *, max_size: int = 4) -> "PostgresJobQueue":
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(url, min_size=1, max_size=max_size, open=False)
        await pool.open(wait=True)
        return cls(pool)

    async def _one(self, sql: str, params: dict[str, Any]) -> IngestJob | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            row = await cur.fetchone()
        return _job(row) if row else None

    async def enqueue(
        self,
        documents: Sequence[DocumentIn],
        chunking: ChunkingConfig | None,
        *,
        max_attempts: int,
        submitted_by: str | None,
        tenant: str,
        priority: int = 0,
    ) -> IngestJob:
        from psycopg.types.json import Jsonb

        payload = {
            "documents": [d.model_dump(mode="json") for d in documents],
            "chunking": chunking.model_dump(mode="json") if chunking else None,
        }
        job = await self._one(
            f"INSERT INTO ingest_jobs (job_id, payload, max_attempts, submitted_by, tenant, "
            f"priority) VALUES (%(id)s, %(p)s, %(m)s, %(by)s, %(t)s, %(pr)s) RETURNING {_COLS}",
            {
                "id": uuid.uuid4().hex,
                "p": Jsonb(payload),
                "m": max_attempts,
                "by": submitted_by,
                "t": tenant,
                "pr": priority,
            },
        )
        assert job is not None
        return job

    async def get(self, job_id: str, *, tenant: str | None = None) -> IngestJob | None:
        return await self._one(
            f"SELECT {_COLS} FROM ingest_jobs WHERE job_id = %(id)s "
            "AND (%(t)s::text IS NULL OR tenant = %(t)s)",
            {"id": job_id, "t": tenant},
        )

    async def claim(self, worker_id: str, lease_s: float) -> IngestJob | None:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "UPDATE ingest_jobs SET status = 'failed', locked_by = NULL, locked_until = NULL, "
                "last_error = 'lease expired on the final attempt', finished_at = now(), "
                "updated_at = now() WHERE status = 'running' AND locked_until < now() "
                "AND attempts >= max_attempts"
            )
            cur = await conn.execute(
                f"""UPDATE ingest_jobs SET status = 'running', locked_by = %(w)s,
                       locked_until = now() + make_interval(secs => %(lease)s),
                       attempts = attempts + 1, result = NULL, processed = 0,
                       updated_at = now()
                    WHERE job_id = (
                        SELECT job_id FROM ingest_jobs
                        WHERE (status = 'queued' AND run_after <= now())
                           OR (status = 'running' AND locked_until < now())
                        ORDER BY priority DESC, run_after, created_at
                        LIMIT 1
                        FOR UPDATE SKIP LOCKED)
                    RETURNING {_COLS}""",
                {"w": worker_id, "lease": lease_s},
            )
            row = await cur.fetchone()
        return _job(row) if row else None

    async def extend(self, job_id: str, worker_id: str, lease_s: float) -> bool:
        job = await self._one(
            f"UPDATE ingest_jobs SET locked_until = now() + make_interval(secs => %(lease)s), "
            f"updated_at = now() WHERE job_id = %(id)s AND status = 'running' "
            f"AND locked_by = %(w)s RETURNING {_COLS}",
            {"id": job_id, "w": worker_id, "lease": lease_s},
        )
        return job is not None

    async def record(self, job_id: str, worker_id: str, outcome: IngestOutcome) -> bool:
        from psycopg.types.json import Jsonb

        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE ingest_jobs SET result = coalesce(result, '[]'::jsonb) || %(o)s, "
                "processed = processed + 1, updated_at = now() "
                "WHERE job_id = %(id)s AND status = 'running' AND locked_by = %(w)s",
                {"id": job_id, "w": worker_id, "o": Jsonb([json.loads(outcome.model_dump_json())])},
            )
            return bool(cur.rowcount > 0)

    async def succeed(
        self, job_id: str, worker_id: str, result: Sequence[IngestOutcome]
    ) -> IngestJob | None:
        from psycopg.types.json import Jsonb

        return await self._one(
            f"UPDATE ingest_jobs SET status = 'succeeded', result = %(r)s, last_error = NULL, "
            f"locked_by = NULL, locked_until = NULL, finished_at = now(), updated_at = now() "
            f"WHERE job_id = %(id)s AND status = 'running' AND locked_by = %(w)s "
            f"RETURNING {_COLS}",
            {
                "id": job_id,
                "w": worker_id,
                "r": Jsonb([json.loads(o.model_dump_json()) for o in result]),
            },
        )

    async def fail(
        self, job_id: str, worker_id: str, error: str, retry_in_s: float | None
    ) -> IngestJob | None:
        if retry_in_s is None:
            sql = (
                "UPDATE ingest_jobs SET status = 'failed', last_error = %(e)s, locked_by = NULL, "
                "locked_until = NULL, finished_at = now(), updated_at = now() "
            )
        else:
            sql = (
                "UPDATE ingest_jobs SET status = 'queued', last_error = %(e)s, locked_by = NULL, "
                "locked_until = NULL, run_after = now() + make_interval(secs => %(d)s), "
                "updated_at = now() "
            )
        return await self._one(
            sql + f"WHERE job_id = %(id)s AND status = 'running' AND locked_by = %(w)s "
            f"RETURNING {_COLS}",
            {"id": job_id, "w": worker_id, "e": error, "d": retry_in_s},
        )

    async def retry(self, job_id: str) -> IngestJob | None:
        return await self._one(
            f"UPDATE ingest_jobs SET status = 'queued', attempts = 0, run_after = now(), "
            f"finished_at = NULL, updated_at = now() WHERE job_id = %(id)s AND status = 'failed' "
            f"RETURNING {_COLS}",
            {"id": job_id},
        )

    async def list(
        self, status: JobStatus | None = None, limit: int = 50, *, tenant: str | None = None
    ) -> list[IngestJob]:
        where = " AND ".join(
            [*(["status = %(s)s"] if status else []), *(["tenant = %(t)s"] if tenant else [])]
        )
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_COLS} FROM ingest_jobs {'WHERE ' + where if where else ''} "
                "ORDER BY created_at DESC LIMIT %(n)s",
                {"s": status, "t": tenant, "n": limit},
            )
            rows = await cur.fetchall()
        return [_job(r) for r in rows]

    async def stats(self) -> QueueStats:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT count(*) FILTER (WHERE status = 'queued'), "
                "count(*) FILTER (WHERE status = 'running'), "
                "count(*) FILTER (WHERE status = 'failed'), "
                "EXTRACT(EPOCH FROM now() - min(created_at) FILTER (WHERE status = 'queued')) "
                "FROM ingest_jobs"
            )
            row = await cur.fetchone()
        assert row is not None
        return QueueStats(
            queued=row[0],
            running=row[1],
            failed=row[2],
            oldest_queued_s=round(float(row[3]), 3) if row[3] is not None else None,
        )

    async def close(self) -> None:
        await self._pool.close()
