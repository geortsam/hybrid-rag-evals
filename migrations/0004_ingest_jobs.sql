-- Background ingestion queue. Workers claim jobs with FOR UPDATE SKIP LOCKED and hold a
-- lease (locked_until) that they renew while working; an expired lease makes the job
-- claimable again. Failed jobs stay in the table as a dead-letter list.

CREATE TABLE IF NOT EXISTS ingest_jobs (
    job_id        text        PRIMARY KEY,
    status        text        NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    payload       jsonb       NOT NULL,
    attempts      integer     NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts  integer     NOT NULL CHECK (max_attempts >= 1),
    run_after     timestamptz NOT NULL DEFAULT now(),
    locked_by     text,
    locked_until  timestamptz,
    result        jsonb,
    last_error    text,
    submitted_by  text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    CHECK ((status = 'running') = (locked_by IS NOT NULL AND locked_until IS NOT NULL))
);

-- What claim() scans: due queued jobs and running jobs whose lease may have expired.
CREATE INDEX IF NOT EXISTS ingest_jobs_claimable
    ON ingest_jobs (run_after, created_at) WHERE status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS ingest_jobs_status_created ON ingest_jobs (status, created_at DESC);
