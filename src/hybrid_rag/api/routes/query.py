from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

from hybrid_rag.api.deps import ContainerDep
from hybrid_rag.api.errors import describe_failure, request_id
from hybrid_rag.api.schemas import (
    ErrorResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    SourceSnippet,
    StreamRevised,
    StreamSentence,
    StreamStarted,
)
from hybrid_rag.api.security import QueryScope
from hybrid_rag.config import Settings
from hybrid_rag.domain.models import RetrievalQuery, RetrievalResult
from hybrid_rag.generation.answerer import (
    AnswerOutcome,
    DoneEvent,
    RetrievalEvent,
    RevisedEvent,
    SentenceEvent,
    StreamEvent,
)
from hybrid_rag.observability.logging import get_logger, query_event
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.retrieval.condense import Turn

router = APIRouter(prefix="/v1", tags=["query"])
log = get_logger("hybrid_rag.query")

_ERRORS: dict[int | str, dict[str, object]] = {503: {"model": ErrorResponse}}
# no-cache: never store a stream; X-Accel-Buffering: tell nginx-style proxies not to buffer it.
_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _history(body: QueryRequest) -> list[Turn]:
    return [Turn(question=t.question, answer=t.answer) for t in body.history]


def _response(rid: str, outcome: AnswerOutcome, include_trace: bool) -> QueryResponse:
    cited = frozenset(ct.key for ct in outcome.answer.citations)
    return QueryResponse(
        request_id=rid,
        answer=outcome.answer,
        sources=[SourceSnippet.from_scored(s, cited) for s in outcome.context],
        retrieval_confidence=outcome.retrieval.confidence,
        degraded=list(outcome.retrieval.degraded),
        subqueries=list(outcome.retrieval.subqueries),
        standalone_question=outcome.standalone_question,
        verification=outcome.verification,
        trace=outcome.trace if include_trace else None,
    )


def _log_completed(question: str, outcome: AnswerOutcome, settings: Settings, **extra: Any) -> None:
    log.info(
        "query.completed",
        **query_event(
            question=question,
            answer=outcome.answer,
            retrieval=outcome.retrieval,
            context=outcome.context,
            verification=outcome.verification,
            trace=outcome.trace,
            include_question_text=settings.log_query_text,
        ),
        **extra,
    )


@router.post("/query", response_model=QueryResponse, responses=_ERRORS)
async def query(
    body: QueryRequest, request: Request, c: ContainerDep, principal: QueryScope
) -> QueryResponse:
    """Grounded answer with inline ``[doc_id:chunk_id]`` citations, or an explicit abstention."""
    rid = request_id(request)
    outcome = await c.answerer.answer(
        body.question,
        top_n=body.top_n,
        filters=body.filters,
        min_rerank_score=body.min_rerank_score,
        include_community=body.include_community,
        tenant=principal.tenant,
        history=_history(body),
        trace=TraceRecorder(request_id=rid),
    )
    _log_completed(
        body.question, outcome, c.settings, streamed=False, history_turns=len(body.history)
    )
    return _response(rid, outcome, body.include_trace)


@router.post(
    "/query/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Server-sent events: `retrieval`, then `sentence` per verified "
            "sentence, `revised` if a citation repair improved the answer, and `done` with "
            "the same body as POST /v1/query. A failure after the stream started is an "
            "`error` event instead of `done`.",
        },
        **_ERRORS,
    },
)
async def query_stream(
    body: QueryRequest,
    request: Request,
    response: Response,
    c: ContainerDep,
    principal: QueryScope,
) -> StreamingResponse:
    """The grounded answer as server-sent events, one verified sentence at a time."""
    rid = request_id(request)
    events = c.answerer.answer_stream(
        body.question,
        top_n=body.top_n,
        filters=body.filters,
        min_rerank_score=body.min_rerank_score,
        include_community=body.include_community,
        tenant=principal.tenant,
        history=_history(body),
        trace=TraceRecorder(request_id=rid),
    )
    # Retrieve before the response starts, so failures up to here are ordinary HTTP errors
    # (503 and so on) rather than error events in a 200 stream.
    try:
        first = await anext(events)
    except BaseException:
        await events.aclose()
        raise
    assert isinstance(first, RetrievalEvent)
    # Headers dependencies set (X-RateLimit-*) are only merged into responses FastAPI builds
    # itself, so copy them onto this one.
    return EventStream(_events(first, events, body, rid, c.settings), {**response.headers})


class EventStream(StreamingResponse):
    """A server-sent event response that closes its generator as soon as the response ends.

    Starlette leaves the generator of an abandoned response (the client disconnected) to the
    garbage collector. Closing it at once closes the model stream, which is what tells the
    model server to stop generating, and billing, for nobody.
    """

    def __init__(self, events: AsyncGenerator[bytes, None], headers: dict[str, str]) -> None:
        super().__init__(
            events, media_type="text/event-stream", headers={**headers, **_SSE_HEADERS}
        )
        self._events = events

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._events.aclose()


def _sse(event: str, data: BaseModel) -> bytes:
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n".encode()


async def _events(
    first: RetrievalEvent,
    events: AsyncGenerator[StreamEvent, None],
    body: QueryRequest,
    rid: str,
    settings: Settings,
) -> AsyncGenerator[bytes, None]:
    state = "disconnected"
    # aclosing: when the client goes away, closing this generator closes the model stream.
    async with aclosing(events):
        try:
            yield _sse(
                "retrieval",
                StreamStarted(
                    request_id=rid,
                    sources=[SourceSnippet.from_scored(s, frozenset()) for s in first.context],
                    retrieval_confidence=first.retrieval.confidence,
                    degraded=list(first.retrieval.degraded),
                    subqueries=list(first.retrieval.subqueries),
                    standalone_question=first.standalone_question,
                    generating=first.generating,
                ),
            )
            async for event in events:
                if isinstance(event, SentenceEvent):
                    r = event.released
                    yield _sse(
                        "sentence",
                        StreamSentence(
                            index=r.index,
                            text=r.sentence.text,
                            citations=r.sentence.citations,
                            separator=r.separator,
                        ),
                    )
                elif isinstance(event, RevisedEvent):
                    yield _sse("revised", StreamRevised(answer=event.answer))
                elif isinstance(event, DoneEvent):
                    state = "done"
                    stats = event.stats
                    _log_completed(
                        body.question,
                        event.outcome,
                        settings,
                        streamed=True,
                        history_turns=len(body.history),
                        stream={
                            "first_token_ms": _ms(stats.first_token_ms),
                            "first_sentence_ms": _ms(stats.first_sentence_ms),
                            "early_sentences": stats.sentences,
                        },
                    )
                    yield _sse("done", _response(rid, event.outcome, body.include_trace))
        except Exception as exc:
            state = "error"
            error, detail = describe_failure(exc)
            yield _sse("error", ErrorResponse(request_id=rid, error=error, detail=detail))
        finally:
            if state == "disconnected":
                log.info("query.stream_disconnected")


def _ms(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


@router.post("/retrieve", response_model=RetrievalResult, responses=_ERRORS)
async def retrieve(
    body: RetrieveRequest, request: Request, c: ContainerDep, principal: QueryScope
) -> RetrievalResult:
    """Retrieval only (no generation): scored candidates with full ranking lineage."""
    trace = TraceRecorder(request_id=request_id(request))
    query = RetrievalQuery(
        text=body.question, top_n=body.top_n, filters=body.filters, tenant=principal.tenant
    )
    result = await c.retriever.retrieve(query, trace)
    log.info(
        "retrieve.completed",
        n_candidates=len(result.candidates),
        confidence=round(result.confidence, 4),
        degraded=list(result.degraded),
        latency_ms={t.stage.value: round(t.duration_ms, 3) for t in trace.timings},
    )
    return result
