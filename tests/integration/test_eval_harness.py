"""The evaluation harness end to end on the shipped golden dataset, fully offline."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hybrid_rag._async import run
from hybrid_rag.cli import app
from hybrid_rag.evals.cassette import CassetteMissError
from hybrid_rag.evals.config_file import ResolvedEvalConfig, load_eval_config
from hybrid_rag.evals.dataset import DatasetError, EvalCorpus, load_dataset
from hybrid_rag.evals.report import calibrate, compare_markdown, evaluate_gate, render_markdown
from hybrid_rag.evals.runner import run_eval
from hybrid_rag.evals.schemas import EvalGate, EvalReport
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration

DATASET = REPO_ROOT / "evals" / "datasets" / "golden_v1.yaml"
OFFLINE = REPO_ROOT / "evals" / "configs" / "offline.yaml"


@pytest.fixture(scope="module")
def corpus() -> EvalCorpus:
    return load_dataset(DATASET)


@pytest.fixture(scope="module")
def offline() -> ResolvedEvalConfig:
    return load_eval_config(OFFLINE)


@pytest.fixture(scope="module")
def report(corpus: EvalCorpus, offline: ResolvedEvalConfig) -> EvalReport:
    return run(run_eval(corpus, offline.settings, offline.eval, offline.gate))


def _without_timing(r: EvalReport) -> dict[str, object]:
    data = r.model_dump(mode="json", exclude={"run_id", "started_at"})
    data["summary"].pop("latency")
    for ex in data["examples"]:
        ex.pop("timings")
        ex.pop("latency_ms")
    return data


def test_dataset_integrity(corpus: EvalCorpus) -> None:
    ds = corpus.dataset
    assert len(ds.examples) >= 40
    assert sum(not e.answerable for e in ds.examples) >= 10
    assert any("multi-hop" in e.tags for e in ds.examples)
    assert {d.doc_id for d in corpus.documents} >= {"billing", "errors", "security"}


def test_tampered_quote_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "evals"
    shutil.copytree(REPO_ROOT / "evals" / "corpus", root / "corpus")
    (root / "datasets").mkdir(parents=True)
    text = DATASET.read_text(encoding="utf-8").replace("within 14 days", "within 15 days")
    (root / "datasets" / "g.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(DatasetError, match="refund-window: quote not found"):
        load_dataset(root / "datasets" / "g.yaml")


def test_offline_baseline_passes_its_gate(report: EvalReport) -> None:
    s = report.summary
    assert s.gate_passed, s.gate_failures
    assert s.n_errors == 0
    assert s.n_examples == len(report.examples)
    assert s.recall_at_k[1] <= s.recall_at_k[3] <= s.recall_at_k[5] <= s.recall_at_k[10]
    assert s.groundedness is not None and s.groundedness > 0.9  # extractive "model"
    assert report.models == {
        "embedding": "fake-hashing",
        "reranker": "fake-overlap",
        "llm": "fake-extractive",
    }
    out_of_domain = s.by_tag["out-of-domain"]
    assert out_of_domain.abstention_accuracy == 1.0
    # The extractive stand-in cites every sentence, so nothing is dropped or repaired.
    assert (s.dropped_sentence_rate, s.citation_repair_rate) == (0.0, 0.0)


def test_runs_are_deterministic(
    corpus: EvalCorpus, offline: ResolvedEvalConfig, report: EvalReport
) -> None:
    again = run(run_eval(corpus, offline.settings, offline.eval, offline.gate))
    assert _without_timing(again) == _without_timing(report)


def test_cassette_record_then_replay_is_identical(
    tmp_path: Path, corpus: EvalCorpus, offline: ResolvedEvalConfig, report: EvalReport
) -> None:
    cassette = str(tmp_path / "c.jsonl")
    record = offline.eval.model_copy(update={"mode": "record", "cassette_path": cassette})
    recorded = run(run_eval(corpus, offline.settings, record, offline.gate))
    lines = Path(cassette).read_text(encoding="utf-8").splitlines()
    assert lines == sorted(lines, key=lambda line: line.split('"key": "')[1])  # stable diffs

    replay = record.model_copy(update={"mode": "replay"})
    replayed = run(run_eval(corpus, offline.settings, replay, offline.gate))

    def results(r: EvalReport) -> dict[str, object]:
        data = _without_timing(r)
        data.pop("config")
        return data

    assert results(replayed) == results(recorded)
    # Rounded replayed vectors must not move any metric relative to the live run.
    assert replayed.summary.model_dump(exclude={"latency"}) == report.summary.model_dump(
        exclude={"latency"}
    )


def test_replay_misses_fail_loudly(tmp_path: Path, offline: ResolvedEvalConfig) -> None:
    replay = offline.eval.model_copy(
        update={"mode": "replay", "cassette_path": str(tmp_path / "missing.jsonl")}
    )
    with pytest.raises(CassetteMissError, match="does not exist"):
        run(run_eval(load_dataset(DATASET), offline.settings, replay, offline.gate))


def test_gate_failures_are_specific(report: EvalReport) -> None:
    strict = EvalGate(
        min_recall_at_5=1.0, min_mrr=None, min_groundedness=None, min_abstention_accuracy=1.0
    )
    failures = evaluate_gate(report.summary, strict)
    assert any(f.startswith("recall@5 ") for f in failures)
    assert any(f.startswith("abstention_accuracy ") for f in failures)
    assert evaluate_gate(report.summary, EvalGate(**dict.fromkeys(EvalGate.model_fields))) == []


def test_markdown_and_compare(report: EvalReport) -> None:
    md = render_markdown(report)
    for section in ("## Summary", "## Latency by stage", "## By tag", "Recall@5", "MRR"):
        assert section in md
    delta = compare_markdown(report, report)
    assert "| MRR |" in delta and "+0.000" in delta
    assert "in-process time only" not in md
    replayed = report.model_copy(
        update={"config": report.config.model_copy(update={"mode": "replay"})}
    )
    assert "in-process time only" in render_markdown(replayed)


def test_calibration_requires_an_ungated_run(
    corpus: EvalCorpus, offline: ResolvedEvalConfig, report: EvalReport
) -> None:
    if any(r.abstention_reason == "low_retrieval_confidence" for r in report.examples):
        with pytest.raises(ValueError, match="min_rerank_score = 0"):
            calibrate(report)
    s = offline.settings
    ungated = s.model_copy(
        update={"abstention": s.abstention.model_copy(update={"min_rerank_score": 0.0})}
    )
    cal = calibrate(run(run_eval(corpus, ungated, offline.eval, offline.gate)))
    zero = cal.points[0]
    assert zero.threshold == 0.0 and zero.generation_skipped == 0.0
    one = cal.points[-1]
    assert one.abstention.recall == 1.0  # threshold 1.0 abstains on (almost) everything
    best = max(p.abstention.accuracy for p in cal.points)
    assert (
        next(p for p in cal.points if p.threshold == cal.recommended_threshold).abstention.accuracy
        == best
    )


def test_cli_eval_run_writes_reports(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["eval", "run", str(DATASET), "-c", str(OFFLINE), "--out", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert len(list(tmp_path.glob("*.md"))) == 1
    assert "Gate: **PASSED**" in result.output


def test_dropped_sentences_and_repairs_are_reported(
    corpus: EvalCorpus, offline: ResolvedEvalConfig
) -> None:
    from hybrid_rag.evals.runner import Providers
    from hybrid_rag.factory import build_embedder, build_reranker
    from hybrid_rag.generation.fake_llm import ScriptedLLM
    from hybrid_rag.generation.prompts import parse_user_message
    from hybrid_rag.providers.llm import ChatMessage

    def respond(messages: Sequence[ChatMessage]) -> str:
        if len(messages) > 2:  # repair request: refuse, so the repair is discarded
            return "Insufficient evidence in the provided documents"
        _, sources = parse_user_message(messages[-1].content)
        return f"An uncited opening sentence. A cited one [{sources[0][0]}]."

    s = offline.settings
    providers = Providers(
        build_embedder(s.embedding), build_reranker(s.reranker), ScriptedLLM(respond)
    )
    r = run(run_eval(corpus, s, offline.eval, offline.gate, providers=providers))
    generated = [e for e in r.examples if e.dropped_sentences is not None]
    assert generated and all(e.dropped_sentences == 1 for e in generated)
    assert all(e.citation_repair_attempts == 1 for e in generated)
    assert r.summary.dropped_sentence_rate == 1.0 and r.summary.citation_repair_rate == 1.0
    skipped = [e for e in r.examples if e.abstention_reason == "low_retrieval_confidence"]
    assert all(e.dropped_sentences is None for e in skipped)
