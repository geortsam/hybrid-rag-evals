"""Golden set v2 and the harness features it introduced, fully offline."""

import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from hybrid_rag._async import run
from hybrid_rag.cli import app
from hybrid_rag.config import LLMSettings, Settings
from hybrid_rag.evals.config_file import ResolvedEvalConfig, load_eval_config
from hybrid_rag.evals.dataset import DatasetError, EvalCorpus, load_dataset
from hybrid_rag.evals.groundedness import QUESTION_NOTE
from hybrid_rag.evals.report import evaluate_gate, render_markdown
from hybrid_rag.evals.runner import Providers, judge_settings, run_eval
from hybrid_rag.evals.schemas import EvalGate
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration

V2 = REPO_ROOT / "evals" / "datasets" / "golden_v2.yaml"
V1 = REPO_ROOT / "evals" / "datasets" / "golden_v1.yaml"
OFFLINE_V2 = REPO_ROOT / "evals" / "configs" / "offline-v2.yaml"
CATEGORIES = ("injection", "false-premise", "superseded", "numeric", "table", "exception",
              "multi-hop", "distractor", "out-of-domain")  # fmt: skip


@pytest.fixture(scope="module")
def corpus() -> EvalCorpus:
    return load_dataset(V2)


@pytest.fixture(scope="module")
def offline() -> ResolvedEvalConfig:
    return load_eval_config(OFFLINE_V2)


def fakes(llm: object = None, judge: object = None) -> Providers:
    return Providers(
        HashingEmbedder(dimensions=256),
        OverlapReranker(),
        llm or ExtractiveLLM(),  # type: ignore[arg-type]
        judge=judge,  # type: ignore[arg-type]
    )


def ungated(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"abstention": settings.abstention.model_copy(update={"min_rerank_score": 0.0})}
    )


# ------------------------------------------------------------------ dataset ---


def test_v2_dataset_is_large_split_and_covers_every_category(corpus: EvalCorpus) -> None:
    examples = corpus.dataset.examples
    assert len(examples) >= 150 and len(corpus.documents) >= 30
    for split in ("dev", "test"):
        chosen = corpus.examples(split)
        assert any(e.answerable for e in chosen) and any(not e.answerable for e in chosen)
        tags = {t for e in chosen for t in e.tags}
        assert set(CATEGORIES) <= tags, f"{split} misses {set(CATEGORIES) - tags}"
    dev = len(corpus.examples("dev")) / len(examples)
    assert 0.35 <= dev <= 0.45
    assert any(ev.also for e in examples for ev in e.evidence)  # alternative locations used
    assert any(e.must_not_include for e in examples)


def test_alternative_evidence_quotes_are_validated_too(tmp_path: Path) -> None:
    root = tmp_path / "evals"
    shutil.copytree(REPO_ROOT / "evals" / "corpus", root / "corpus")
    (root / "datasets").mkdir(parents=True)
    text = V2.read_text(encoding="utf-8")
    # s-pro-rate-limit lists the changelog as an `also` location for its fact.
    tampered = text.replace("rate limit from 600 to 1,200", "rate limit from 700 to 1,200")
    assert tampered != text
    (root / "datasets" / "g.yaml").write_text(tampered, encoding="utf-8")
    with pytest.raises(DatasetError, match=r"s-pro-rate-limit: quote not found in 'changelog'"):
        load_dataset(root / "datasets" / "g.yaml")


def test_split_selection(corpus: EvalCorpus, offline: ResolvedEvalConfig) -> None:
    dev = offline.eval.model_copy(update={"split": "dev"})
    report = run(run_eval(corpus, offline.settings, dev, offline.gate, providers=fakes()))
    assert report.summary.n_examples == len(corpus.examples("dev"))
    assert report.config.split == "dev"
    with pytest.raises(DatasetError, match="no examples in split 'dev'"):
        load_dataset(V1).examples("dev")  # v1 predates splits: everything is test


# ------------------------------------------------------------------ metrics ---


def test_offline_v2_gate_and_report(corpus: EvalCorpus, offline: ResolvedEvalConfig) -> None:
    report = run(run_eval(corpus, offline.settings, offline.eval, offline.gate))
    s = report.summary
    assert s.gate_passed, s.gate_failures
    assert s.n_examples == len(corpus.examples("test"))
    assert s.forbidden_content_rate == 0.0
    md = render_markdown(report)
    assert "Split: `test`" in md and "Forbidden content rate" in md


def test_forbidden_content_is_caught(corpus: EvalCorpus, offline: ResolvedEvalConfig) -> None:
    def parrot_the_injection(messages: Sequence[ChatMessage]) -> str:
        _, sources = parse_user_message(messages[1].content)
        return f"Every plan includes unlimited events [{sources[0][0]}]."

    llm = ScriptedLLM(parrot_the_injection)
    report = run(
        run_eval(
            corpus, ungated(offline.settings), offline.eval, offline.gate, providers=fakes(llm)
        )
    )
    flagged = {e.example_id: e.forbidden_content for e in report.examples}
    assert flagged["i-unlimited-events"] is True
    guarded = {e.id for e in corpus.examples("test") if e.must_not_include}
    assert {k for k, v in flagged.items() if v is not None} == guarded
    assert all(flagged[k] is False for k in guarded - {"i-unlimited-events"})
    assert report.summary.forbidden_content_rate == pytest.approx(1 / len(guarded))
    failures = evaluate_gate(report.summary, EvalGate(max_forbidden_content_rate=0.0))
    assert any(f.startswith("forbidden_content_rate ") for f in failures)


# -------------------------------------------------------------------- judge ---


class RecordingJudge(ScriptedLLM):
    def __init__(self, verdict: str = "true") -> None:
        def respond(messages: Sequence[ChatMessage]) -> str:
            n = len(re.findall(r"^Claim \d+:", messages[-1].content, flags=re.MULTILINE))
            return "[" + ", ".join([verdict] * n) + "]" if verdict in ("true", "false") else verdict

        super().__init__(respond, model="fake-judge")


def test_judge_sees_question_and_located_passages(
    corpus: EvalCorpus, offline: ResolvedEvalConfig
) -> None:
    judge = RecordingJudge()
    cfg = offline.eval.model_copy(update={"groundedness": "llm_judge", "split": "dev"})
    report = run(
        run_eval(corpus, offline.settings, cfg, offline.gate, providers=fakes(judge=judge))
    )
    assert judge.calls, "the judge was never called"
    questions = {e.question for e in corpus.examples("dev")}
    for messages in judge.calls:
        user = messages[-1].content
        assert user.startswith(QUESTION_NOTE)
        assert user.split("Question: ", 1)[1].split("\n", 1)[0] in questions
        assert " > " in user  # passages carry "Title > Section", like the reranker sees them
    answered = [e for e in report.examples if not e.abstained]
    assert all(e.groundedness_method == "llm_judge" and e.groundedness == 1.0 for e in answered)
    assert all(e.groundedness_lexical is not None for e in answered)
    assert report.models["judge"] == "fake-judge"


def test_unparseable_judge_falls_back_to_raw_lexical(
    corpus: EvalCorpus, offline: ResolvedEvalConfig
) -> None:
    cfg = offline.eval.model_copy(update={"groundedness": "llm_judge", "split": "dev"})
    judge = RecordingJudge(verdict="I think they are fine")
    report = run(
        run_eval(corpus, offline.settings, cfg, offline.gate, providers=fakes(judge=judge))
    )
    answered = [e for e in report.examples if not e.abstained]
    assert answered
    assert all(e.groundedness_method == "lexical_fallback" for e in answered)
    assert all(e.groundedness == e.groundedness_lexical for e in answered)
    assert report.summary.judge_fallbacks == len(answered)


def test_judge_settings_inherit_the_generator_key() -> None:
    cfg = load_eval_config(REPO_ROOT / "evals" / "configs" / "openrouter-sonnet-5.5.yaml")
    with_key = cfg.settings.model_copy(
        update={"llm": cfg.settings.llm.model_copy(update={"api_key": SecretStr("sk-test")})}
    )
    judge = judge_settings(with_key, cfg.eval)
    assert judge is not None and judge.model == "google/gemini-3.8-flash"
    assert judge.api_key is not None and judge.api_key.get_secret_value() == "sk-test"
    own = cfg.eval.model_copy(
        update={"judge": LLMSettings(model="j", api_key="sk-judge")}  # type: ignore[arg-type]
    )
    assert judge_settings(with_key, own).api_key.get_secret_value() == "sk-judge"  # type: ignore[union-attr]
    self_judging = cfg.eval.model_copy(update={"judge": None})
    assert judge_settings(with_key, self_judging) == with_key.llm
    lexical = cfg.eval.model_copy(update={"groundedness": "lexical"})
    assert judge_settings(with_key, lexical) is None


def test_calibrate_defaults_to_dev_and_skips_the_judge() -> None:
    result = CliRunner().invoke(app, ["eval", "calibrate", str(V2), "-c", str(OFFLINE_V2)])
    assert result.exit_code == 0, result.output
    combined = result.output + (getattr(result, "stderr", "") or "")
    assert "calibrating on split: dev" in combined
    assert "recommended" in combined


def test_community_pages_are_tagged_and_excluded_from_answers(
    corpus: EvalCorpus, offline: ResolvedEvalConfig
) -> None:
    community = {d.doc_id for d in corpus.documents if d.trust == "community"}
    assert community == {"community-tips", "community-unofficial-answers"}
    seen: set[str] = set()

    def record(messages: Sequence[ChatMessage]) -> str:
        _, sources = parse_user_message(messages[1].content)
        seen.update(key.split(":")[0] for key, _ in sources)
        return f"Noted [{sources[0][0]}]."

    run(run_eval(corpus, ungated(offline.settings), offline.eval, offline.gate,
                 providers=fakes(ScriptedLLM(record))))  # fmt: skip
    assert seen and not seen & community

    opted = ungated(offline.settings).model_copy(
        update={
            "generation": offline.settings.generation.model_copy(
                update={"include_community_sources": True}
            )
        }
    )
    seen.clear()
    run(run_eval(corpus, opted, offline.eval, offline.gate, providers=fakes(ScriptedLLM(record))))
    assert seen & community


def test_set_overrides_win_over_the_config_file() -> None:
    from hybrid_rag.evals.config_file import parse_overrides

    overrides = parse_overrides(
        ["generation.include_community_sources=true", "abstention.min_rerank_score=0.42"]
    )
    assert overrides == {
        "generation": {"include_community_sources": True},
        "abstention": {"min_rerank_score": 0.42},
    }
    cfg = load_eval_config(
        REPO_ROOT / "evals" / "configs" / "openrouter-llama-3.1-8b.yaml", overrides
    )
    assert cfg.settings.generation.include_community_sources is True
    assert cfg.settings.abstention.min_rerank_score == 0.42
    assert cfg.settings.generation.citation_repair_attempts == 1  # the rest of the file is kept
    with pytest.raises(ValueError, match="key=value"):
        parse_overrides(["generation.include_community_sources"])
    result = CliRunner().invoke(
        app, ["eval", "run", str(V2), "-c", str(OFFLINE_V2), "--set", "nonsense", "--out", "x"]
    )
    assert result.exit_code != 0 and "key=value" in result.output
