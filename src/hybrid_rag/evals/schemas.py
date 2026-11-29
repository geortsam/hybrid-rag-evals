"""Golden dataset and evaluation report schemas.

Relevance is labelled by *evidence quote*, not by chunk id: a retrieved chunk is relevant
if it belongs to ``evidence.doc_id`` and contains the (whitespace-normalised) quote, or
overlaps its character span. Golden labels therefore survive re-chunking, which is exactly
when you most want to compare retrieval quality.
"""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    model_validator,
)

from hybrid_rag.domain.models import DocId, StageTiming

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


class EvalModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ------------------------------------------------------------------- dataset ---


class EvidenceSpan(EvalModel):
    doc_id: DocId
    quote: str = Field(min_length=8, description="Verbatim substring of the source document.")


class GoldenExample(EvalModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    question: str = Field(min_length=1)
    answerable: bool
    evidence: tuple[EvidenceSpan, ...] = ()
    reference_answer: str | None = None
    must_include: tuple[str, ...] = Field(
        default=(), description="Key facts a correct answer must state (case-insensitive)."
    )
    tags: tuple[str, ...] = Field(
        default=(), description="e.g. 'multi-hop', 'lexical-only', 'distractor', 'out-of-domain'."
    )

    @model_validator(mode="after")
    def _labels_match_answerability(self) -> Self:
        if self.answerable and (not self.evidence or self.reference_answer is None):
            raise ValueError(f"{self.id}: answerable examples need evidence and a reference")
        if not self.answerable and (self.evidence or self.must_include):
            raise ValueError(f"{self.id}: unanswerable examples must not carry evidence")
        return self


class GoldenDataset(EvalModel):
    name: str
    version: str
    corpus_dir: str = Field(description="Path (relative to the dataset file) of source docs.")
    examples: tuple[GoldenExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [e.id for e in self.examples]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate example ids: {dupes}")
        return self


# -------------------------------------------------------------------- config ---


class EvalConfig(EvalModel):
    k_values: tuple[Annotated[int, Field(ge=1, le=50)], ...] = Field(
        default=(1, 3, 5, 10), min_length=1
    )
    mode: Literal["live", "record", "replay"] = Field(
        default="live",
        description=(
            "live: call the configured providers. record: call them and write every response "
            "to the cassette. replay: serve every model call from the cassette and fail on a "
            "miss - real-model runs become reproducible offline."
        ),
    )
    cassette_path: str = "evals/cassettes/default.jsonl"
    groundedness: Literal["lexical", "llm_judge"] = Field(
        default="lexical",
        description="lexical is deterministic; llm_judge uses the configured LLM (cassette-able).",
    )
    support_threshold: Fraction = Field(
        default=0.6, description="Per-sentence support score needed to count as grounded."
    )
    concurrency: Annotated[int, Field(ge=1, le=64)] = 4

    @property
    def max_k(self) -> int:
        return max(self.k_values)


class EvalGate(EvalModel):
    """Minimums that fail CI when a change regresses quality. ``None`` disables a check."""

    min_recall_at_5: Fraction | None = 0.80
    min_mrr: Fraction | None = 0.60
    min_groundedness: Fraction | None = 0.85
    min_abstention_accuracy: Fraction | None = 0.80
    min_must_include_hit_rate: Fraction | None = None
    max_p95_latency_ms: NonNegativeFloat | None = None  # meaningless in replay mode


# -------------------------------------------------------------------- report ---


class ExampleResult(EvalModel):
    example_id: str
    question: str
    answerable: bool
    tags: tuple[str, ...] = ()
    retrieved_keys: tuple[str, ...]
    relevant_ranks: tuple[int, ...] = Field(description="1-based ranks of relevant hits.")
    recall_at_k: dict[int, Fraction]
    reciprocal_rank: Fraction
    retrieval_confidence: Fraction = 0.0
    abstained: bool
    abstention_reason: str | None = None
    abstention_correct: bool
    groundedness: Fraction | None = Field(
        description="Share of answer sentences supported by their cited passages; "
        "None if abstained."
    )
    citation_precision: Fraction | None = Field(
        description="Share of cited chunks that are relevant per the golden evidence."
    )
    must_include_hit_rate: Fraction | None
    dropped_sentences: NonNegativeInt | None = Field(
        default=None,
        description="Substantive sentences the citation check removed from the served answer; "
        "None when generation was skipped.",
    )
    citation_repair_attempts: NonNegativeInt = 0
    answer_text: str
    timings: tuple[StageTiming, ...]
    latency_ms: NonNegativeFloat
    cost_usd: NonNegativeFloat
    error: str | None = None


class AbstentionMetrics(EvalModel):
    accuracy: Fraction
    precision: Fraction = Field(description="Of abstentions, share on truly unanswerable items.")
    recall: Fraction = Field(description="Of unanswerable items, share the system abstained on.")
    false_abstention_rate: Fraction = Field(
        description="Share of answerable items the system abstained on."
    )


class LatencyMetrics(EvalModel):
    p50_ms: NonNegativeFloat
    p95_ms: NonNegativeFloat
    by_stage_p50_ms: dict[str, NonNegativeFloat]
    by_stage_p95_ms: dict[str, NonNegativeFloat]


class TagSummary(EvalModel):
    n: int
    recall_at_5: Fraction | None = None
    mrr: Fraction | None = None
    abstention_accuracy: Fraction
    groundedness: Fraction | None = None


class EvalSummary(EvalModel):
    n_examples: int
    n_answerable: int
    n_unanswerable: int
    n_errors: int = 0
    recall_at_k: dict[int, Fraction] = Field(description="Macro-averaged over answerable items.")
    mrr: Fraction
    groundedness: Fraction | None = Field(description="Mean over answered (non-abstained) items.")
    citation_precision: Fraction | None
    must_include_hit_rate: Fraction | None
    dropped_sentence_rate: Fraction | None = Field(
        default=None,
        description="Of generated answers, share that lost at least one uncited sentence.",
    )
    citation_repair_rate: Fraction | None = Field(
        default=None, description="Of generated answers, share that needed a repair call."
    )
    abstention: AbstentionMetrics
    latency: LatencyMetrics
    total_cost_usd: NonNegativeFloat
    cost_priced: bool
    cost_by_model_usd: dict[str, NonNegativeFloat] = Field(
        default_factory=dict, description="Spend per model, highest first (rerank included)."
    )
    by_tag: dict[str, TagSummary] = Field(default_factory=dict)
    gate_passed: bool
    gate_failures: tuple[str, ...] = ()


class EvalReport(EvalModel):
    run_id: str
    started_at: datetime
    git_sha: str | None
    dataset: str
    dataset_version: str
    config: EvalConfig
    gate: EvalGate
    models: dict[str, str] = Field(description="Role -> model name (embedding, reranker, llm).")
    settings_fingerprint: str = Field(
        description="Hash of retrieval/model settings so two reports are comparable."
    )
    summary: EvalSummary
    examples: tuple[ExampleResult, ...]


class CalibrationPoint(EvalModel):
    threshold: Fraction
    abstention: AbstentionMetrics
    generation_skipped: Fraction = Field(
        description="Share of queries the gate stops before any LLM call (cost saved)."
    )


class CalibrationReport(EvalModel):
    """Abstention quality as a function of ``min_rerank_score``.

    Built from one run with the gate disabled (threshold 0): generation does not depend on
    the threshold, so ``abstain(t) = confidence < t or model/citation abstention`` is exact.
    """

    run_id: str
    points: tuple[CalibrationPoint, ...]
    recommended_threshold: Fraction
