from fastapi import APIRouter, Request

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.api.errors import request_id
from hybrid_rag.api.schemas import (
    ErrorResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    SourceSnippet,
)
from hybrid_rag.api.security import QueryScope
from hybrid_rag.domain.models import RetrievalQuery, RetrievalResult
from hybrid_rag.observability.logging import get_logger, query_event
from hybrid_rag.observability.timing import TraceRecorder

router = APIRouter(prefix="/v1", tags=["query"])
log = get_logger("hybrid_rag.query")

_ERRORS: dict[int | str, dict[str, object]] = {503: {"model": ErrorResponse}}


@router.post("/query", response_model=QueryResponse, responses=_ERRORS)
async def query(
    body: QueryRequest, request: Request, c: ContainerDep, _: QueryScope
) -> QueryResponse:
    """Grounded answer with inline ``[doc_id:chunk_id]`` citations, or an explicit abstention."""
    rid = request_id(request)
    outcome = await c.answerer.answer(
        body.question,
        top_n=body.top_n,
        filters=body.filters,
        min_rerank_score=body.min_rerank_score,
        include_community=body.include_community,
        trace=TraceRecorder(request_id=rid),
    )
    log.info(
        "query.completed",
        **query_event(
            question=body.question,
            answer=outcome.answer,
            retrieval=outcome.retrieval,
            context=outcome.context,
            verification=outcome.verification,
            trace=outcome.trace,
            include_question_text=c.settings.log_query_text,
        ),
    )
    cited = frozenset(ct.key for ct in outcome.answer.citations)
    return QueryResponse(
        request_id=rid,
        answer=outcome.answer,
        sources=[SourceSnippet.from_scored(s, cited) for s in outcome.context],
        retrieval_confidence=outcome.retrieval.confidence,
        degraded=list(outcome.retrieval.degraded),
        verification=outcome.verification,
        trace=outcome.trace if body.include_trace else None,
    )


@router.post("/retrieve", response_model=RetrievalResult, responses=_ERRORS)
async def retrieve(
    body: RetrieveRequest, request: Request, c: ContainerDep, _: QueryScope
) -> RetrievalResult:
    """Retrieval only (no generation): scored candidates with full ranking lineage."""
    trace = TraceRecorder(request_id=request_id(request))
    result = await c.retriever.retrieve(
        RetrievalQuery(text=body.question, top_n=body.top_n, filters=body.filters), trace
    )
    log.info(
        "retrieve.completed",
        n_candidates=len(result.candidates),
        confidence=round(result.confidence, 4),
        degraded=list(result.degraded),
        latency_ms={t.stage.value: round(t.duration_ms, 3) for t in trace.timings},
    )
    return result
