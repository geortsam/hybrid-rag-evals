from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.api.schemas import ErrorResponse, JobList, JobView
from hybrid_rag.api.security import IngestScope
from hybrid_rag.jobs.queue import JobStatus

router = APIRouter(prefix="/v1", tags=["jobs"])


@router.get("/jobs/{job_id}", response_model=JobView, responses={404: {"model": ErrorResponse}})
async def get_job(job_id: str, c: ContainerDep, _: IngestScope) -> JobView:
    """Status of an ingest job: queued, running, succeeded (with outcomes) or failed."""
    job = await c.jobs.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"job {job_id!r} not found")
    return JobView.of(job)


@router.get("/jobs", response_model=JobList)
async def list_jobs(
    c: ContainerDep,
    _: IngestScope,
    status_: Annotated[JobStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> JobList:
    """Recent jobs, newest first; ``status=failed`` is the dead-letter list."""
    return JobList(jobs=[JobView.of(j) for j in await c.jobs.list(status_, limit)])
