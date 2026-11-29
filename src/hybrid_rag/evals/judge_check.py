"""Meta-evaluation of groundedness scorers against hand-labelled claims.

An LLM judge is only useful if it agrees with careful human labels, so this measures it.
Each item is a claim, the evidence passage(s) it cites and a human verdict. Passages are the
full paragraphs that contain the cited quotes, headed by document title and section, as a
judge sees them in an eval run (``Chunk.contextual_text``). The judge and
the lexical scorer are both scored on the same items, per error category, so their blind
spots are visible: lexical support cannot see a flipped negation, for example.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import yaml
from pydantic import Field, model_validator

from hybrid_rag.domain.models import DocId
from hybrid_rag.evals.groundedness import judge_claims
from hybrid_rag.evals.metrics import lexical_support
from hybrid_rag.evals.schemas import EvalModel, EvidenceQuote, Fraction
from hybrid_rag.ingestion.loaders import load_paths
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.text import normalize_text


class JudgeItem(EvalModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    question: str | None = Field(
        default=None, description="The question the claim answers; the judge sees it."
    )
    claim: str = Field(min_length=1)
    evidence: tuple[EvidenceQuote, ...] = Field(min_length=1)
    supported: bool
    category: str = Field(description="e.g. supported-paraphrase, unsupported-negation.")


class JudgeCalibrationSet(EvalModel):
    name: str
    version: str
    corpus_dir: str
    items: tuple[JudgeItem, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [i.id for i in self.items]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate item ids: {dupes}")
        return self


class ScorerResult(EvalModel):
    method: str
    n: int
    accuracy: Fraction
    unsupported_precision: Fraction = Field(
        description="Of claims the scorer rejected, the share that really are unsupported."
    )
    unsupported_recall: Fraction = Field(
        description="Of really unsupported claims, the share the scorer rejected."
    )
    by_category: dict[str, Fraction]
    wrong: tuple[str, ...] = Field(description="Ids the scorer got wrong.")


class JudgeCheckReport(EvalModel):
    run_id: str
    started_at: datetime
    dataset: str
    dataset_version: str
    judge_model: str
    judge: ScorerResult
    lexical: ScorerResult
    unparseable: int = Field(description="Items whose judge output could not be parsed.")


class JudgeSetError(ValueError):
    pass


def load_judge_set(path: Path) -> tuple[JudgeCalibrationSet, dict[str, list[str]]]:
    """The set plus, per item id, the paragraphs that contain its evidence quotes."""
    data = JudgeCalibrationSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    corpus_dir = (path.parent / data.corpus_dir).resolve()
    loaded = load_paths([corpus_dir])
    docs = {d.doc_id: normalize_text(d.text) for d in loaded}
    titles = {d.doc_id: d.title or str(d.doc_id) for d in loaded}
    passages: dict[str, list[str]] = {}
    for item in data.items:
        passages[item.id] = [
            _passage(docs, titles, ev.doc_id, ev.quote, item.id) for ev in item.evidence
        ]
    return data, passages


def _passage(
    docs: dict[DocId | None, str],
    titles: dict[DocId | None, str],
    doc_id: str,
    quote: str,
    item: str,
) -> str:
    """The paragraph holding the quote, headed "Title > Section" like a chunk's context."""
    text = docs.get(doc_id)
    if text is None:
        raise JudgeSetError(f"{item}: unknown document {doc_id!r}")
    needle = normalize_text(quote)
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if needle in line]
    if len(hits) != 1:
        raise JudgeSetError(f"{item}: quote found {len(hits)} times in {doc_id!r}: {quote[:60]!r}")
    section = next(
        (lines[i][3:].strip() for i in range(hits[0], -1, -1) if lines[i].startswith("## ")), None
    )
    header = " > ".join(p for p in (titles[doc_id], section) if p)
    return f"{header}\n\n{lines[hits[0]]}"


def _score(method: str, items: tuple[JudgeItem, ...], verdicts: dict[str, bool]) -> ScorerResult:
    judged = [i for i in items if i.id in verdicts]
    correct = [i for i in judged if verdicts[i.id] == i.supported]
    rejected = [i for i in judged if not verdicts[i.id]]
    unsupported = [i for i in judged if not i.supported]
    by_cat: dict[str, list[bool]] = {}
    for i in judged:
        by_cat.setdefault(i.category, []).append(verdicts[i.id] == i.supported)
    return ScorerResult(
        method=method,
        n=len(judged),
        accuracy=len(correct) / len(judged) if judged else 0.0,
        unsupported_precision=(
            sum(1 for i in rejected if not i.supported) / len(rejected) if rejected else 1.0
        ),
        unsupported_recall=(
            sum(1 for i in unsupported if not verdicts[i.id]) / len(unsupported)
            if unsupported
            else 1.0
        ),
        by_category={c: sum(v) / len(v) for c, v in sorted(by_cat.items())},
        wrong=tuple(i.id for i in judged if verdicts[i.id] != i.supported),
    )


async def run_judge_check(
    data: JudgeCalibrationSet,
    passages: dict[str, list[str]],
    judge: LLMProvider,
    *,
    lexical_threshold: float,
    concurrency: int = 4,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> JudgeCheckReport:
    started = clock()
    slots = asyncio.Semaphore(concurrency)

    async def one(item: JudgeItem) -> tuple[str, bool | None]:
        evidence = [(f"e{n}", p) for n, p in enumerate(passages[item.id], start=1)]
        async with slots:
            verdicts = await judge_claims([(item.claim, evidence)], judge, item.question)
        return item.id, verdicts[0] if verdicts else None

    results = await asyncio.gather(*(one(i) for i in data.items))
    judge_verdicts = {k: v for k, v in results if v is not None}
    # Lexical scoring in eval runs sees raw chunk text, so score it on the bare paragraph:
    # header words would inflate its overlap.
    lexical_verdicts = {
        i.id: lexical_support(i.claim, [p.split("\n\n", 1)[-1] for p in passages[i.id]])
        >= lexical_threshold
        for i in data.items
    }
    return JudgeCheckReport(
        run_id=f"{started:%Y%m%dT%H%M%SZ}-judge",
        started_at=started,
        dataset=data.name,
        dataset_version=data.version,
        judge_model=judge.model,
        judge=_score("llm_judge", data.items, judge_verdicts),
        lexical=_score("lexical", data.items, lexical_verdicts),
        unparseable=sum(1 for _, v in results if v is None),
    )


def render_judge_check(report: JudgeCheckReport) -> str:
    j, lx = report.judge, report.lexical
    cats = sorted(set(j.by_category) | set(lx.by_category))
    lines = [
        f"# Judge check `{report.run_id}`",
        "",
        f"- Dataset: **{report.dataset}** v{report.dataset_version} ({lx.n} labelled claims)",
        f"- Judge: `{report.judge_model}` - unparseable outputs: {report.unparseable}",
        "",
        f"| Metric | Judge (`{report.judge_model}`) | Lexical |",
        "|---|---|---|",
        f"| Accuracy | {j.accuracy:.3f} | {lx.accuracy:.3f} |",
        f"| Unsupported claims caught (recall) | {j.unsupported_recall:.3f} | "
        f"{lx.unsupported_recall:.3f} |",
        f"| Rejections that were right (precision) | {j.unsupported_precision:.3f} | "
        f"{lx.unsupported_precision:.3f} |",
        "",
        "| Category | Judge accuracy | Lexical accuracy |",
        "|---|---|---|",
        *(
            f"| {c} | {_cell(j.by_category.get(c))} | {_cell(lx.by_category.get(c))} |"
            for c in cats
        ),
        "",
        f"Judge got wrong: {', '.join(j.wrong) or 'none'}",
        "",
        f"Lexical got wrong: {', '.join(lx.wrong) or 'none'}",
    ]
    return "\n".join(lines) + "\n"


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
