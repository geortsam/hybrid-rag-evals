"""End-to-end grounded answering.

retrieve ─► pre-generation gate ─(abstain: no LLM call)
                 │ pass
                 ▼
          budgeted context ─► LLM ─► citation verification ─► GroundedAnswer
"""

import asyncio
from dataclasses import dataclass

from hybrid_rag.config import AbstentionSettings, GenerationSettings
from hybrid_rag.domain.models import (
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
from hybrid_rag.generation.citations import abstain, verify_answer
from hybrid_rag.generation.prompts import build_prompt, select_context
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import Retriever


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
        trace: TraceRecorder | None = None,
    ) -> AnswerOutcome:
        trace = trace or TraceRecorder()
        retrieval = await self._retriever.retrieve(
            RetrievalQuery(text=question, top_n=top_n, filters=filters or {}), trace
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
        return self._outcome(answer, retrieval, context, verification, trace)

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
