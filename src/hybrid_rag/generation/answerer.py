"""End-to-end grounded answering.

retrieve ─► pre-generation gate ─(abstain: no LLM call)
                 │ pass
                 ▼
          budgeted context ─► LLM ─► citation verification ─► GroundedAnswer
                                ▲              │ uncited sentences would be dropped
                                └── repair ◄───┘ (bounded; same verification)
"""

import asyncio
from dataclasses import dataclass

from hybrid_rag.config import AbstentionSettings, GenerationSettings
from hybrid_rag.domain.models import (
    TRUST_KEY,
    CitationVerification,
    GroundedAnswer,
    Metadata,
    QueryTrace,
    RetrievalQuery,
    RetrievalResult,
    ScoredChunk,
    Stage,
)
from hybrid_rag.generation.abstention import pre_generation_gate
from hybrid_rag.generation.citations import abstain, uncited_sentences, verify_answer
from hybrid_rag.generation.prompts import (
    Prompt,
    build_prompt,
    build_repair_messages,
    repair_context,
    select_context,
)
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import Retriever

log = get_logger("hybrid_rag.answerer")


@dataclass(frozen=True, slots=True)
class AnswerOutcome:
    answer: GroundedAnswer
    retrieval: RetrievalResult
    context: tuple[ScoredChunk, ...]  # passages actually shown to the model
    verification: CitationVerification | None  # None when generation was skipped
    trace: QueryTrace


class GroundedAnswerer:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        *,
        generation: GenerationSettings,
        abstention: AbstentionSettings,
        pricing: PriceTable | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._gen = generation
        self._abst = abstention
        self._pricing = pricing or PriceTable()
        self._slots = asyncio.Semaphore(generation.max_concurrency)

    async def answer(
        self,
        question: str,
        *,
        top_n: int | None = None,
        filters: Metadata | None = None,
        min_rerank_score: float | None = None,
        include_community: bool | None = None,
        trace: TraceRecorder | None = None,
    ) -> AnswerOutcome:
        trace = trace or TraceRecorder()
        retrieval = await self._retriever.retrieve(
            RetrievalQuery(
                text=question,
                top_n=top_n,
                filters=self.answer_filters(filters, include_community),
            ),
            trace,
        )
        threshold = self._abst.min_rerank_score if min_rerank_score is None else min_rerank_score
        reason = pre_generation_gate(
            retrieval, min_score=threshold, min_supporting=self._abst.min_supporting_chunks
        )
        if reason is not None:
            return self._outcome(abstain(reason), retrieval, (), None, trace)

        context = select_context(
            retrieval.candidates,
            max_tokens=self._gen.max_context_tokens,
            min_score=self._gen.context_min_score,
            max_chunks=self._gen.max_context_chunks,
        )
        prompt = build_prompt(question, context)
        async with self._slots:
            with trace.stage(Stage.GENERATE):
                completion = await self._llm.complete(prompt.messages)
        trace.add_usage(completion.usage)
        with trace.stage(Stage.VERIFY_CITATIONS):
            answer, verification = verify_answer(
                completion.text,
                prompt.context_keys,
                policy=self._gen.uncited_sentence_policy,
                finish_reason=completion.finish_reason,
            )
        answer, verification = await self._repair(
            prompt, completion.text, answer, verification, trace
        )
        return self._outcome(answer, retrieval, context, verification, trace)

    def answer_filters(self, filters: Metadata | None, include_community: bool | None) -> Metadata:
        """The store filters an answer uses: community sources are left out unless allowed.

        Filtering in the store, rather than after retrieval, keeps untrusted chunks from
        taking reranker slots or raising the confidence that lets a question past the gate.
        """
        allowed = (
            self._gen.include_community_sources if include_community is None else include_community
        )
        merged = dict(filters or {})
        if TRUST_KEY in merged and not allowed:
            raise ValueError(f"filtering on {TRUST_KEY!r} requires include_community=true")
        if not allowed:
            merged[TRUST_KEY] = "official"
        return merged

    async def _repair(
        self,
        prompt: Prompt,
        raw: str,
        answer: GroundedAnswer,
        verification: CitationVerification,
        trace: TraceRecorder,
    ) -> tuple[GroundedAnswer, CitationVerification]:
        """Ask the model to re-cite sentences the check would drop; keep a repair only if it
        verifies with fewer dropped sentences and is still an answer.

        Repairs are best-effort: a failed repair call serves the already-verified answer
        instead of failing the request.
        """
        attempts = 0
        repaired = False
        while (
            verification.dropped_sentences > 0
            and not verification.model_abstained
            and attempts < self._gen.citation_repair_attempts
        ):
            attempts += 1
            shown = build_prompt(
                prompt.question,
                repair_context(
                    prompt.context,
                    {c.key for c in answer.citations},
                    self._gen.citation_repair_extra_sources,
                ),
            )
            messages = build_repair_messages(
                shown, raw, uncited_sentences(raw, prompt.context_keys)
            )
            try:
                async with self._slots:
                    with trace.stage(Stage.REPAIR_CITATIONS):
                        fixed = await self._llm.complete(messages)
            except ProviderError as exc:
                log.warning("citation_repair_failed", error=str(exc), attempt=attempts)
                break
            trace.add_usage(fixed.usage)
            with trace.stage(Stage.VERIFY_CITATIONS):
                # Only passages shown in the repair call count as valid citations.
                candidate, checked = verify_answer(
                    fixed.text,
                    shown.context_keys,
                    policy=self._gen.uncited_sentence_policy,
                    finish_reason=fixed.finish_reason,
                )
            if candidate.abstained or checked.dropped_sentences >= verification.dropped_sentences:
                break
            answer, verification, raw, repaired = candidate, checked, fixed.text, True
        if attempts == 0:
            return answer, verification
        return answer, verification.model_copy(
            update={"repair_attempts": attempts, "repaired": repaired}
        )

    def _outcome(
        self,
        answer: GroundedAnswer,
        retrieval: RetrievalResult,
        context: tuple[ScoredChunk, ...],
        verification: CitationVerification | None,
        trace: TraceRecorder,
    ) -> AnswerOutcome:
        return AnswerOutcome(
            answer=answer,
            retrieval=retrieval,
            context=context,
            verification=verification,
            trace=QueryTrace(
                request_id=trace.request_id,
                timings=tuple(trace.timings),
                usage=tuple(trace.usage),
                cost=self._pricing.estimate(trace.usage),
                total_ms=trace.elapsed_ms(),
            ),
        )
