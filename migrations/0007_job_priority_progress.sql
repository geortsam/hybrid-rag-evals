-- Job priorities and per-document progress. Workers claim the highest priority first, then
-- the job due longest. While a job runs, each finished document's outcome is appended to
-- `result` and counted in `processed`; a new attempt starts both again.

ALTER TABLE ingest_jobs
    ADD COLUMN priority  smallint NOT NULL DEFAULT 0 CHECK (priority BETWEEN -10 AND 10),
    ADD COLUMN processed integer  NOT NULL DEFAULT 0 CHECK (processed >= 0);

-- What claim() scans, in the order it takes jobs.
DROP INDEX IF EXISTS ingest_jobs_claimable;
CREATE INDEX ingest_jobs_claimable
    ON ingest_jobs (priority DESC, run_after, created_at) WHERE status IN ('queued', 'running');
