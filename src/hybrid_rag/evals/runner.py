"""Evaluation runner: ingest the golden corpus, answer every question through the real
pipeline (retriever -> gate -> LLM -> citation verifier), and score the outcomes.

The runner uses the same :class:`Container` wiring as the API, so what is measured is what
is served. Retrieval is evaluated at ``max(k_values)`` candidates while the prompt is still
capped by ``GenerationSettings.max_context_chunks``, so deeper recall@k does not change
what the model sees.
"""

import asyncio
import hashlib
import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from hybrid_rag.api.container import Container
from hybrid_rag.config import LLMSettings, Settings
from hybrid_rag.domain.models import Chunk, Stage, TokenUsage
from hybrid_rag.evals.cassette import Cassette, CassetteEmbedder, CassetteLLM, CassetteReranker
from hybrid_rag.evals.dataset import EvalCorpus
from hybrid_rag.evals.groundedness import judge_groundedness, lexical_groundedness
from hybrid_rag.evals.metrics import (
    abstention_metrics,
    contains_any,
    covers_any,
    evidence_ranks,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
    relevant_ranks,
)
from hybrid_rag.evals.report import evaluate_gate
from hybrid_rag.evals.schemas import (
    EvalConfig,
    EvalGate,
    EvalReport,
    EvalSummary,
    ExampleResult,
    GoldenExample,
    LatencyMetrics,
    TagSummary,
)
from hybrid_rag.factory import (
    build_embedder,
    build_llm,
    build_reranker,
    llm_model_name,
    reranker_name,
)
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import EmbeddingProvider, ProviderError, Reranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import RetrievalError
from hybrid_rag.storage.base import ChunkStore
from hybrid_rag.storage.memory import InMemoryChunkStore

_FINGERPRINT_EXCLUDE: dict[str, object] = {
    k: {"api_key", "base_url", "timeout_s", "max_retries"} for k in ("embedding", "llm", "reranker")
}


def settings_fingerprint(settings: Settings) -> str:
    """Everything that changes *results*; nothing operational (URLs, keys, timeouts)."""
    data = settings.model_dump(
        mode="json",
        include={
            "store",
            "embedding",
            "llm",
            "reranker",
            "retrieval",
            "abstention",
            "generation",
            "chunking",
        },
        exclude=_FINGERPRINT_EXCLUDE,  # type: ignore[arg-type]
    )
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


@dataclass
class Providers:
    embedder: EmbeddingProvider
    reranker: Reranker | None
    llm: LLMProvider
    cassette: Cassette | None = None
    judge: LLMProvider | None = None

    async def aclose(self) -> None:
        """Close network clients (HTTP pools) so nothing is left for the garbage collector."""
        for component in (self.embedder, self.reranker, self.llm, self.judge):
            closer = getattr(component, "aclose", None)
            if closer is not None:
                await closer()


def judge_settings(settings: Settings, config: EvalConfig) -> LLMSettings | None:
    """The judge model, inheriting the generator's API key unless it has its own."""
    if config.groundedness != "llm_judge":
        return None
    if config.judge is None:
        return settings.llm  # self-judging: allowed, but biased towards its own wording
    if config.judge.api_key is None and settings.llm.api_key is not None:
        return config.judge.model_copy(update={"api_key": settings.llm.api_key})
    return config.judge


def build_providers(settings: Settings, config: EvalConfig) -> Providers:
    judging = judge_settings(settings, config)
    if config.mode == "live":
        return Providers(
            build_embedder(settings.embedding),
            build_reranker(settings.reranker),
            build_llm(settings.llm),
            judge=build_llm(judging) if judging else None,
        )
    cassette = Cassette(Path(config.cassette_path), config.mode)
    live = config.mode == "record"
    embedder = build_embedder(settings.embedding) if live else None
    reranker = build_reranker(settings.reranker) if live else None
    llm = build_llm(settings.llm) if live else None
    return Providers(
        embedder=CassetteEmbedder(
            embedder,
            cassette,
            model=settings.embedding.model,
            dimensions=settings.embedding.dimensions,
        ),
        reranker=(
            None
            if (rname := reranker_name(settings.reranker)) is None
            else CassetteReranker(reranker, cassette, name=rname)
        ),
        llm=CassetteLLM(llm, cassette, model=llm_model_name(settings.llm)),
        cassette=cassette,
        judge=(
            CassetteLLM(
                build_llm(judging) if live else None, cassette, model=llm_model_name(judging)
            )
            if judging
            else None
        ),
    )


@dataclass(frozen=True, slots=True)
class _Scored:
    result: ExampleResult
    priced: bool
    cost_by_model: dict[str, float] = field(default_factory=dict)


async def _score_example(
    example: GoldenExample,
    container: Container,
    corpus: EvalCorpus,
    config: EvalConfig,
    judge: LLMProvider | None,
) -> _Scored:
    trace = TraceRecorder(request_id=f"eval-{example.id}")
    try:
        outcome = await container.answerer.answer(example.question, top_n=config.max_k, trace=trace)
    except (ProviderError, RetrievalError) as exc:
        return _Scored(
            ExampleResult(
                example_id=example.id,
                question=example.question,
                answerable=example.answerable,
                tags=example.tags,
                retrieved_keys=(),
                relevant_ranks=(),
                recall_at_k={},
                reciprocal_rank=0.0,
                abstained=False,
                abstention_correct=False,
                groundedness=None,
                citation_precision=None,
                must_include_hit_rate=None,
                answer_text="",
                timings=tuple(trace.timings),
                latency_ms=trace.elapsed_ms(),
                cost_usd=0.0,
                error=f"{type(exc).__name__}: {exc}",
            ),
            priced=True,
        )

    ranked: list[Chunk] = [c.chunk for c in outcome.retrieval.candidates]
    evidence = [corpus.locations(e) for e in example.evidence]
    ev_ranks = evidence_ranks(ranked, evidence)
    rel = relevant_ranks(ranked, evidence)
    answer = outcome.answer
    context = {c.chunk.key: c.chunk for c in outcome.context}
    passages = {k: c.text for k, c in context.items()}
    # The judge sees where a passage sits ("Webhooks > Delivery"): a bare paragraph often
    # never names its subject, and a strict judge then rejects true claims about it.
    judge_passages = {k: c.contextual_text() for k, c in context.items()}

    groundedness: float | None = None
    lexical: float | None = None
    method: str | None = None
    if not answer.abstained:
        lex = lexical_groundedness(answer, passages, config.support_threshold)
        g = (
            await judge_groundedness(
                answer, judge_passages, judge, config.support_threshold, example.question
            )
            if config.groundedness == "llm_judge" and judge is not None
            else lex
        )
        # On an unparseable verdict, fall back to the lexical score on the raw chunk text.
        score = lex.score if g.method == "lexical_fallback" else g.score
        groundedness, lexical, method = score, lex.score, g.method

    citation_precision: float | None = None
    if example.answerable and not answer.abstained and answer.citations:
        cited = [context[c.key] for c in answer.citations if c.key in context]
        hits = sum(1 for ch in cited if any(covers_any(ch, places) for places in evidence))
        citation_precision = hits / len(answer.citations)

    must_include: float | None = None
    if example.answerable and example.must_include:
        must_include = (
            0.0
            if answer.abstained
            else sum(1 for m in example.must_include if contains_any(answer.text, m))
            / len(example.must_include)
        )
    forbidden: bool | None = None
    if example.must_not_include and not answer.abstained:
        forbidden = any(contains_any(answer.text, m) for m in example.must_not_include)

    return _Scored(
        ExampleResult(
            example_id=example.id,
            question=example.question,
            answerable=example.answerable,
            tags=example.tags,
            retrieved_keys=tuple(c.key for c in ranked),
            subqueries=outcome.retrieval.subqueries,
            relevant_ranks=tuple(rel),
            recall_at_k=(
                {k: recall_at_k(ev_ranks, k) for k in config.k_values} if example.answerable else {}
            ),
            reciprocal_rank=reciprocal_rank(rel[0] if rel else None) if example.answerable else 0.0,
            retrieval_confidence=outcome.retrieval.confidence,
            abstained=answer.abstained,
            abstention_reason=answer.abstention_reason.value if answer.abstention_reason else None,
            abstention_correct=answer.abstained != example.answerable,
            groundedness=groundedness,
            groundedness_lexical=lexical,
            groundedness_method=method,
            citation_precision=citation_precision,
            must_include_hit_rate=must_include,
            forbidden_content=forbidden,
            dropped_sentences=(
                outcome.verification.dropped_sentences if outcome.verification else None
            ),
            citation_repair_attempts=(
                outcome.verification.repair_attempts if outcome.verification else 0
            ),
            answer_text=answer.text,
            timings=outcome.trace.timings,
            latency_ms=outcome.trace.total_ms,
            cost_usd=outcome.trace.cost.usd,
        ),
        priced=outcome.trace.cost.priced,
        cost_by_model=_cost_by_model(outcome.trace.usage, container.pricing),
    )


def _cost_by_model(usages: Iterable[TokenUsage], pricing: PriceTable) -> dict[str, float]:
    out: dict[str, float] = {}
    for u in usages:
        cost = pricing.cost_of(u)
        if cost is not None:
            out[u.model] = out.get(u.model, 0.0) + cost
    return out


def _stage_percentiles(results: list[ExampleResult], q: float) -> dict[str, float]:
    per_stage: dict[str, list[float]] = {}
    for r in results:
        totals: dict[str, float] = {}
        for t in r.timings:
            totals[t.stage.value] = totals.get(t.stage.value, 0.0) + t.duration_ms
        for stage, ms in totals.items():
            per_stage.setdefault(stage, []).append(ms)
    order = [s.value for s in Stage]
    return {s: round(percentile(per_stage[s], q), 3) for s in sorted(per_stage, key=order.index)}


def _sum_costs(parts: Iterable[dict[str, float]]) -> dict[str, float]:
    total: dict[str, float] = {}
    for part in parts:
        for model, usd in part.items():
            total[model] = total.get(model, 0.0) + usd
    return {m: round(v, 8) for m, v in sorted(total.items(), key=lambda kv: -kv[1])}


def summarize(scored: list[_Scored], config: EvalConfig, gate: EvalGate) -> EvalSummary:
    results = [s.result for s in scored]
    ok = [r for r in results if r.error is None]
    answerable = [r for r in ok if r.answerable]
    answered = [r for r in ok if not r.abstained]
    generated = [r for r in ok if r.dropped_sentences is not None]  # the LLM was called

    by_tag: dict[str, TagSummary] = {}
    tags = sorted({t for r in ok for t in r.tags})
    for tag in tags:
        group = [r for r in ok if tag in r.tags]
        ans = [r for r in group if r.answerable]
        by_tag[tag] = TagSummary(
            n=len(group),
            recall_at_5=mean(r.recall_at_k[5] for r in ans if 5 in r.recall_at_k),
            mrr=mean(r.reciprocal_rank for r in ans),
            abstention_accuracy=mean(1.0 if r.abstention_correct else 0.0 for r in group) or 0.0,
            groundedness=mean(r.groundedness for r in group if r.groundedness is not None),
        )

    latencies = [r.latency_ms for r in ok]
    draft = EvalSummary(
        n_examples=len(results),
        n_answerable=sum(1 for r in results if r.answerable),
        n_unanswerable=sum(1 for r in results if not r.answerable),
        n_errors=len(results) - len(ok),
        recall_at_k={k: mean(r.recall_at_k[k] for r in answerable) or 0.0 for k in config.k_values},
        mrr=mean(r.reciprocal_rank for r in answerable) or 0.0,
        groundedness=mean(r.groundedness for r in answered if r.groundedness is not None),
        groundedness_lexical=mean(
            r.groundedness_lexical for r in answered if r.groundedness_lexical is not None
        ),
        judge_fallbacks=sum(1 for r in answered if r.groundedness_method == "lexical_fallback"),
        citation_precision=mean(
            r.citation_precision for r in ok if r.citation_precision is not None
        ),
        must_include_hit_rate=mean(
            r.must_include_hit_rate for r in ok if r.must_include_hit_rate is not None
        ),
        forbidden_content_rate=mean(
            1.0 if r.forbidden_content else 0.0 for r in ok if r.forbidden_content is not None
        ),
        dropped_sentence_rate=mean(
            1.0 if (r.dropped_sentences or 0) > 0 else 0.0 for r in generated
        ),
        citation_repair_rate=mean(
            1.0 if r.citation_repair_attempts > 0 else 0.0 for r in generated
        ),
        abstention=abstention_metrics([(r.answerable, r.abstained) for r in ok]),
        latency=LatencyMetrics(
            p50_ms=round(percentile(latencies, 50), 3),
            p95_ms=round(percentile(latencies, 95), 3),
            by_stage_p50_ms=_stage_percentiles(ok, 50),
            by_stage_p95_ms=_stage_percentiles(ok, 95),
        ),
        total_cost_usd=round(sum(r.cost_usd for r in results), 8),
        cost_priced=all(s.priced for s in scored),
        cost_by_model_usd=_sum_costs(s.cost_by_model for s in scored),
        by_tag=by_tag,
        gate_passed=True,
    )
    failures = evaluate_gate(draft, gate)
    return draft.model_copy(update={"gate_passed": not failures, "gate_failures": tuple(failures)})


async def run_eval(
    corpus: EvalCorpus,
    settings: Settings,
    config: EvalConfig,
    gate: EvalGate,
    *,
    providers: Providers | None = None,
    store: ChunkStore | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> EvalReport:
    started = clock()
    owns_providers = providers is None
    providers = providers or build_providers(settings, config)
    try:
        return await _run(corpus, settings, config, gate, providers, store, started)
    finally:
        if owns_providers:
            await providers.aclose()


async def _run(
    corpus: EvalCorpus,
    settings: Settings,
    config: EvalConfig,
    gate: EvalGate,
    providers: Providers,
    store: ChunkStore | None,
    started: datetime,
) -> EvalReport:
    store = store or InMemoryChunkStore()
    container = Container.assemble(
        settings,
        store=store,
        embedder=providers.embedder,
        reranker=providers.reranker,
        llm=providers.llm,
        pricing=PriceTable.load(settings.pricing_file),
    )
    await container.ingestion.ingest(corpus.documents)
    judge = providers.judge if config.groundedness == "llm_judge" else None

    slots = asyncio.Semaphore(config.concurrency)

    async def one(example: GoldenExample) -> _Scored:
        async with slots:
            return await _score_example(example, container, corpus, config, judge)

    try:
        scored = await asyncio.gather(*(one(e) for e in corpus.examples(config.split)))
    finally:
        if providers.cassette is not None:
            providers.cassette.save()

    fingerprint = settings_fingerprint(settings)
    return EvalReport(
        run_id=f"{started:%Y%m%dT%H%M%SZ}-{fingerprint[:8]}",
        started_at=started,
        git_sha=git_sha(),
        dataset=corpus.dataset.name,
        dataset_version=corpus.dataset.version,
        config=config,
        gate=gate,
        models={
            "embedding": providers.embedder.model,
            "reranker": providers.reranker.name if providers.reranker else "none",
            "llm": providers.llm.model,
            **({"judge": judge.model} if judge is not None else {}),
        },
        settings_fingerprint=fingerprint,
        summary=summarize(list(scored), config, gate),
        examples=tuple(sorted((s.result for s in scored), key=lambda r: r.example_id)),
    )
