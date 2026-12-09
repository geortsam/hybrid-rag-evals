from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.api.schemas import ErrorResponse, IngestRequest, IngestResponse, JobView
from hybrid_rag.api.security import IngestScope, QueryScope
from hybrid_rag.domain.models import Document
from hybrid_rag.observability.logging import get_logger

router = APIRouter(prefix="/v1", tags=["documents"])
log = get_logger("hybrid_rag.ingest")


@router.post(
    "/ingest",
    response_model=IngestResponse | JobView,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"model": IngestResponse, "description": "With wait=true: ingested in the request."},
        202: {"model": JobView, "description": "Queued; poll status_url."},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def ingest(
    body: IngestRequest,
    response: Response,
    c: ContainerDep,
    principal: IngestScope,
    wait: Annotated[
        bool,
        Query(description="Ingest within the request and return the outcomes (small batches)."),
    ] = False,
) -> IngestResponse | JobView:
    """Queue documents for ingestion (202 + job), or with ``wait=true`` ingest them now (200).

    Either way ingestion is idempotent: unchanged documents are skipped without re-embedding.
    """
    if wait:
        outcomes = await c.ingestion.ingest(body.documents, body.chunking, tenant=principal.tenant)
        log.info(
            "ingest.completed",
            documents=len(outcomes),
            created=sum(o.status == "created" for o in outcomes),
            updated=sum(o.status == "updated" for o in outcomes),
            unchanged=sum(o.status == "unchanged" for o in outcomes),
            chunks=sum(o.chunk_count for o in outcomes),
        )
        response.status_code = status.HTTP_200_OK
        return IngestResponse(documents=outcomes)
    job = await c.jobs.enqueue(
        body.documents,
        body.chunking,
        max_attempts=c.settings.ingest.max_attempts,
        submitted_by=principal.label,
        tenant=principal.tenant,
        priority=body.priority,
    )
    log.info("job.enqueued", job_id=job.job_id, documents=len(job.documents), priority=job.priority)
    view = JobView.of(job)
    response.headers["Location"] = view.status_url
    return view


@router.get("/documents/{doc_id}", response_model=Document)
async def get_document(doc_id: str, c: ContainerDep, principal: QueryScope) -> Document:
    doc = await c.store.get_document(doc_id, tenant=principal.tenant)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {doc_id!r} not found")
    return doc


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: str, c: ContainerDep, principal: IngestScope) -> Response:
    if not await c.store.delete_document(doc_id, tenant=principal.tenant):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {doc_id!r} not found")
    log.info("document.deleted", doc_id=doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
