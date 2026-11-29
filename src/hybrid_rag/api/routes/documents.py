from fastapi import APIRouter, HTTPException, Response, status

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.api.schemas import ErrorResponse, IngestRequest, IngestResponse
from hybrid_rag.api.security import IngestScope, QueryScope
from hybrid_rag.domain.models import Document
from hybrid_rag.observability.logging import get_logger

router = APIRouter(prefix="/v1", tags=["documents"])
log = get_logger("hybrid_rag.ingest")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def ingest(body: IngestRequest, c: ContainerDep, _: IngestScope) -> IngestResponse:
    """Idempotent upsert: unchanged documents are skipped without re-embedding."""
    outcomes = await c.ingestion.ingest(body.documents, body.chunking)
    log.info(
        "ingest.completed",
        documents=len(outcomes),
        created=sum(o.status == "created" for o in outcomes),
        updated=sum(o.status == "updated" for o in outcomes),
        unchanged=sum(o.status == "unchanged" for o in outcomes),
        chunks=sum(o.chunk_count for o in outcomes),
    )
    return IngestResponse(documents=outcomes)


@router.get("/documents/{doc_id}", response_model=Document)
async def get_document(doc_id: str, c: ContainerDep, _: QueryScope) -> Document:
    doc = await c.store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {doc_id!r} not found")
    return doc


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(doc_id: str, c: ContainerDep, _: IngestScope) -> Response:
    if not await c.store.delete_document(doc_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"document {doc_id!r} not found")
    log.info("document.deleted", doc_id=doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
