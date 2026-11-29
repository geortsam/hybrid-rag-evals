import json
from pathlib import Path

import pytest
import structlog

from hybrid_rag.domain.models import (
    QueryTrace,
    RetrievalQuery,
    RetrievalResult,
    Stage,
    StageTiming,
    TokenUsage,
)
from hybrid_rag.generation.citations import verify_answer
from hybrid_rag.observability.cost import ModelPrice, PriceTable
from hybrid_rag.observability.logging import configure_logging, get_logger, query_event
from hybrid_rag.observability.timing import TraceRecorder
from tests.conftest import PRICING_FILE, scored_chunk


def test_price_table_estimates_and_flags_unknown_models() -> None:
    table = PriceTable(models={"gen": ModelPrice(input_per_mtok=2.0, output_per_mtok=10.0)})
    est = table.estimate([TokenUsage(model="gen", prompt_tokens=1_000, completion_tokens=500)])
    assert est.usd == pytest.approx(0.002 + 0.005)
    assert est.priced
    est = table.estimate(
        [TokenUsage(model="gen", prompt_tokens=1), TokenUsage(model="??", prompt_tokens=5)]
    )
    assert not est.priced
    assert table.estimate([]).priced
    # A call that billed nothing (a local cross-encoder) needs no price entry.
    assert table.estimate([TokenUsage(model="local-cross-encoder")]).priced


def test_price_table_prefers_reported_cost_and_prices_searches() -> None:
    table = PriceTable(
        models={
            "gen": ModelPrice(input_per_mtok=2.0, output_per_mtok=10.0),
            "rerank": ModelPrice(per_search_usd=0.002),
        }
    )
    reported = TokenUsage(model="gen", prompt_tokens=1_000, reported_cost_usd=0.0123)
    searches = TokenUsage(model="rerank", search_units=3)
    unknown_but_reported = TokenUsage(model="??", prompt_tokens=9, reported_cost_usd=0.001)
    est = table.estimate([reported, searches, unknown_but_reported])
    assert est.usd == pytest.approx(0.0123 + 0.006 + 0.001)
    assert est.reported_usd == pytest.approx(0.0133)
    assert est.priced  # a provider-reported cost needs no price-table entry
    assert table.cost_of(TokenUsage(model="??", completion_tokens=1)) is None


def test_price_table_loading(tmp_path: Path) -> None:
    assert PriceTable.load(tmp_path / "missing.yaml").models == {}
    repo = PriceTable.load(PRICING_FILE)
    assert repo.models["fake-extractive"].output_per_mtok == 0.0


def test_trace_recorder_times_failed_stages_too() -> None:
    ticks = iter([0.0, 1.0, 1.5, 3.0])
    trace = TraceRecorder(request_id="r", clock=lambda: next(ticks))
    with pytest.raises(RuntimeError), trace.stage(Stage.RERANK):
        raise RuntimeError("boom")
    assert trace.timings == [StageTiming(stage=Stage.RERANK, duration_ms=500.0)]
    assert trace.elapsed_ms() == 3000.0


def make_event(include_text: bool) -> dict[str, object]:
    ctx = (scored_chunk("billing", 0, "Refunds take 5 days."),)
    answer, ver = verify_answer("Refunds take 5 days [billing:c0000].", {"billing:c0000"})
    trace = QueryTrace(
        request_id="r1",
        timings=(
            StageTiming(stage=Stage.RERANK, duration_ms=2.0),
            StageTiming(stage=Stage.GENERATE, duration_ms=30.0),
            StageTiming(stage=Stage.GENERATE, duration_ms=10.0),
        ),
        usage=(
            TokenUsage(model="emb", prompt_tokens=4),
            TokenUsage(model="gen", prompt_tokens=100, completion_tokens=20),
            TokenUsage(model="gen", prompt_tokens=50, completion_tokens=5),
        ),
        cost=PriceTable().estimate([]),
        total_ms=45.0,
    )
    retrieval = RetrievalResult(query=RetrievalQuery(text="q"), candidates=ctx, confidence=0.9)
    return query_event(
        question="my account 12345 refund?",
        answer=answer,
        retrieval=retrieval,
        context=ctx,
        verification=ver,
        trace=trace,
        include_question_text=include_text,
    )


def test_query_event_is_flat_and_private_by_default() -> None:
    event = make_event(include_text=False)
    assert "question" not in event
    assert event["question_len"] == len("my account 12345 refund?")
    assert event["latency_ms"] == {"total": 45.0, "rerank": 2.0, "generate": 40.0}
    assert event["tokens"] == {
        "emb": {"prompt": 4, "completion": 0},
        "gen": {"prompt": 150, "completion": 25},
    }
    assert event["n_citations"] == 1 and event["abstained"] is False
    assert event["verification"] == {
        "clean": True,
        "kept": 1,
        "dropped": 0,
        "removed_citations": 0,
        "model_abstained": False,
        "finish_reason": None,
        "repair_attempts": 0,
        "repaired": False,
    }
    json.dumps(event)  # must be JSON-serialisable as-is
    assert make_event(include_text=True)["question"] == "my account 12345 refund?"


def test_json_logging_includes_bound_request_id(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json=True)
    with structlog.contextvars.bound_contextvars(request_id="abc123"):
        get_logger("t").info("query.completed", cost_usd=0.0)
    get_logger("t").debug("hidden")
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 1
    assert lines[0]["event"] == "query.completed"
    assert lines[0]["request_id"] == "abc123"
    assert lines[0]["level"] == "info"
    assert "timestamp" in lines[0]
