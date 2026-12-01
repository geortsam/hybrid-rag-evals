"""Structured logging (structlog). One JSON object per line on stdout.

``request_id`` is bound per HTTP request via contextvars, so every event emitted while
serving a request carries it without threading it through call signatures.
"""

import hashlib
import logging
import sys
from collections.abc import Sequence
from typing import Any

import structlog

from hybrid_rag.domain.models import (
    CitationVerification,
    GroundedAnswer,
    QueryTrace,
    RetrievalResult,
    ScoredChunk,
)


def configure_logging(level: str = "INFO", *, json: bool = True) -> None:
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.dict_tracebacks if json else structlog.dev.set_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> Any:
    return structlog.get_logger(name) if name else structlog.get_logger()


def question_fields(question: str, include_text: bool) -> dict[str, Any]:
    if include_text:
        return {"question": question}
    return {
        "question_len": len(question),
        "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:16],
    }


def query_event(
    *,
    question: str,
    answer: GroundedAnswer,
    retrieval: RetrievalResult,
    context: Sequence[ScoredChunk],
    verification: CitationVerification | None,
    trace: QueryTrace,
    include_question_text: bool = False,
) -> dict[str, Any]:
    """Flat, dashboard-friendly summary of one answered (or abstained) query."""
    stage_ms: dict[str, float] = {}
    for t in trace.timings:
        stage_ms[t.stage.value] = round(stage_ms.get(t.stage.value, 0.0) + t.duration_ms, 3)
    tokens: dict[str, dict[str, int]] = {}
    for u in trace.usage:
        agg = tokens.setdefault(u.model, {"prompt": 0, "completion": 0})
        agg["prompt"] += u.prompt_tokens
        agg["completion"] += u.completion_tokens
        if u.search_units:
            agg["search_units"] = agg.get("search_units", 0) + u.search_units
    event: dict[str, Any] = {
        **question_fields(question, include_question_text),
        "abstained": answer.abstained,
        "abstention_reason": answer.abstention_reason.value if answer.abstention_reason else None,
        "confidence": round(retrieval.confidence, 4),
        "degraded": list(retrieval.degraded),
        "n_candidates": len(retrieval.candidates),
        "n_subqueries": len(retrieval.subqueries),
        "n_context": len(context),
        # Non-zero only when a request opted in to unverified sources: worth alerting on.
        "n_community_context": sum(
            1 for c in context if c.chunk.metadata.get("trust") == "community"
        ),
        "n_citations": len(answer.citations),
        "latency_ms": {"total": round(trace.total_ms, 3), **stage_ms},
        "tokens": tokens,
        "cost_usd": trace.cost.usd,
        "cost_reported_usd": trace.cost.reported_usd,
        "cost_priced": trace.cost.priced,
    }
    if verification is not None:
        event["verification"] = {
            "clean": verification.clean,
            "kept": verification.kept_sentences,
            "dropped": verification.dropped_sentences,
            "removed_citations": len(verification.removed_citations),
            "model_abstained": verification.model_abstained,
            "finish_reason": verification.finish_reason,
            "repair_attempts": verification.repair_attempts,
            "repaired": verification.repaired,
        }
    return event
