from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from hybrid_rag.evals.judge_check import (
    JudgeSetError,
    load_judge_set,
    render_judge_check,
    run_judge_check,
)
from hybrid_rag.generation.fake_llm import ScriptedLLM
from hybrid_rag.providers.llm import ChatMessage
from tests.conftest import REPO_ROOT

SET = REPO_ROOT / "evals" / "datasets" / "judge_calibration_v1.yaml"


def test_passages_are_whole_paragraphs_headed_by_title_and_section() -> None:
    data, passages = load_judge_set(SET)
    assert len(data.items) == 60
    assert sum(i.supported for i in data.items) == 28
    first = passages["v-webhook-retries"][0]
    header, paragraph = first.split("\n\n", 1)
    assert header == "Webhooks > Delivery and retries"
    assert paragraph.startswith("An endpoint must respond")  # the whole paragraph, not the quote
    assert all(i.question for i in data.items)


@pytest.mark.parametrize(
    ("quote", "message"),
    [("this sentence is not in the corpus", "found 0 times"), ("Enterprise", "found 2 times")],
)
def test_quotes_must_locate_exactly_one_paragraph(tmp_path: Path, quote: str, message: str) -> None:
    data = yaml.safe_load(SET.read_text(encoding="utf-8"))
    data["corpus_dir"] = str((REPO_ROOT / "evals" / "corpus" / "orbitra_v2").resolve())
    data["items"] = [{**data["items"][0], "evidence": [{"doc_id": "billing", "quote": quote}]}]
    path = tmp_path / "set.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(JudgeSetError, match=message):
        load_judge_set(path)


async def test_scores_judge_and_lexical_against_the_labels() -> None:
    data, passages = load_judge_set(SET)
    seen: list[str] = []

    def always_true(messages: Sequence[ChatMessage]) -> str:
        seen.append(messages[-1].content)
        return "[true]"

    report = await run_judge_check(
        data, passages, ScriptedLLM(always_true, model="yes-man"), lexical_threshold=0.6
    )
    j = report.judge
    assert j.n == 60 and j.accuracy == pytest.approx(28 / 60)
    assert j.unsupported_recall == 0.0  # it never rejects anything
    assert j.unsupported_precision == 1.0  # vacuous: no rejections to be wrong about
    assert j.by_category["supported-verbatim"] == 1.0
    assert j.by_category["unsupported-negation"] == 0.0
    assert len(j.wrong) == 32
    assert report.lexical.n == 60 and report.unparseable == 0
    assert all("Question: " in s for s in seen)
    md = render_judge_check(report)
    assert "| Accuracy | 0.467 |" in md and "`yes-man`" in md


async def test_unparseable_judge_output_is_counted_not_guessed() -> None:
    data, passages = load_judge_set(SET)
    report = await run_judge_check(
        data, passages, ScriptedLLM(lambda m: "looks fine to me"), lexical_threshold=0.6
    )
    assert report.unparseable == 60
    assert report.judge.n == 0
    assert report.lexical.n == 60
