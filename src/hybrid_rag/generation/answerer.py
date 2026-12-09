"""End-to-end grounded answering.

retrieve ─► pre-generation gate ─(abstain: no LLM call)
                 │ pass
                 ▼
          budgeted context ─► LLM ─► citation verification ─► GroundedAnswer
                                ▲              │ uncited sentences would be dropped
                                └── repair ◄───┘ (bounded; same verification)

:meth:`GroundedAnswerer.answer_stream` runs the same pipeline but streams the model's
output, releasing each sentence as soon as it passes the citation check.
"""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from hybrid_rag.config import AbstentionSettings, GenerationSettings
from hybrid_rag.domain.models import (
    DEFAULT_TENANT,
    TRUST_KEY,
    AbstentionReason,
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
from hybrid_rag.generation.citations import (
    ReleasedSentence,
    SentenceReleaser,
    abstain,
    uncited_sentences,
    verify_answer,
)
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
from hybrid_rag.providers.llm import Completion, LLMProvider, stream_completion
from hybrid_rag.retrieval.condense import QuestionCondenser, Turn
from hybrid_rag.retrieval.decompose import QueryDecomposer
from hybrid_rag.retrieval.hybrid import Retriever

log = get_logger("hybrid_rag.answerer")


@dataclass(frozen=True, slots=True)
class AnswerOutcome:
    answer: GroundedAnswer
    retrieval: RetrievalResult
    context: tuple[ScoredChunk, ...]  # passages actually shown to the model
    verification: CitationVerification | None  # None when generation was skipped
    trace: QueryTrace
    standalone_question: str | None = None  # what was searched, when history was given


# ------------------------------------------------------------------ stream events ---


@dataclass(frozen=True, slots=True)
class RetrievalEvent:
    """First event: the passages the answer will be grounded in."""

    retrieval: RetrievalResult
    context: tuple[ScoredChunk, ...]
    generating: bool  # False: the gate abstained; DoneEvent follows with no sentences
    standalone_question: str | None = None


@dataclass(frozen=True, slots=True)
class SentenceEvent:
    """A sentence that passed the citation check. Never taken back, only revised."""

    released: ReleasedSentence


@dataclass(frozen=True, slots=True)
class RevisedEvent:
    """A citation repair improved the answer: this replaces every sentence streamed so far."""

    answer: GroundedAnswer


@dataclass(frozen=True, slots=True)
class StreamStats:
    first_token_ms: float | None  # since the request started
    first_sentence_ms: float | None
    sentences: int  # streamed before the end (released early, not the final flush)


@dataclass(frozen=True, slots=True)
class DoneEvent:
    outcome: AnswerOutcome
    stats: StreamStats


StreamEvent = RetrievalEvent | SentenceEvent | RevisedEvent | DoneEvent


@dataclass(frozen=True, slots=True)
class _Prepared:
    retrieval: RetrievalResult
    context: tuple[ScoredChunk, ...]
    prompt: Prompt | None  # None when the gate abstained
    gate: AbstentionReason | None
    standalone: str | None = None  # the rewritten follow-up, when history was given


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
        self._decomposer = QueryDecomposer(llm, max_parts=generation.max_question_parts)
        self._condenser = QuestionCondenser(llm, max_turns=generation.history_turns)

    async def answer(
        self,
        question: str,
        *,
        top_n: int | None = None,
        filters: Metadata | None = None,
        min_rerank_score: float | None = None,
        include_community: bool | None = None,
        tenant: str = DEFAULT_TENANT,
        history: Sequence[Turn] = (),
        trace: TraceRecorder | None = None,
    ) -> AnswerOutcome:
        """Answer from ``tenant``'s documents only. With ``history`` (earlier turns of a
        conversation), the question is first rewritten to stand on its own."""
        trace = trace or TraceRecorder()
        prep = await self._prepare(
            question, top_n, filters, min_rerank_score, include_community, tenant, history, trace
        )
        if prep.prompt is None:
            return self._gated(prep, trace)
        async with self._slots:
            with trace.stage(Stage.GENERATE):
                completion = await self._llm.complete(prep.prompt.messages)
        trace.add_usage(completion.usage)
        answer, verification = self._verify(prep.prompt, completion.text, completion, trace)
        answer, verification = await self._repair(
            prep.prompt, completion.text, answer, verification, trace
        )
        return self._outcome(answer, prep, verification, trace)

    async def answer_stream(
        self,
        question: str,
        *,
        top_n: int | None = None,
        filters: Metadata | None = None,
        min_rerank_score: float | None = None,
        include_community: bool | None = None,
        tenant: str = DEFAULT_TENANT,
        history: Sequence[Turn] = (),
        trace: TraceRecorder | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Like :meth:`answer`, as events: retrieval, sentences as they verify, done.

        The answer in the final event is what :meth:`answer` would return for the same
        model output. A sentence is released only once it is final and cited, so a client
        can show it at once; if a citation repair then improves the answer, a
        :class:`RevisedEvent` replaces what was streamed. Close the iterator to stop early:
        that closes the model stream too.
        """
        trace = trace or TraceRecorder()
        prep = await self._prepare(
            question, top_n, filters, min_rerank_score, include_community, tenant, history, trace
        )
        yield RetrievalEvent(
            prep.retrieval,
            prep.context,
            generating=prep.prompt is not None,
            standalone_question=prep.standalone,
        )
        if prep.prompt is None:
            yield DoneEvent(self._gated(prep, trace), StreamStats(None, None, 0))
            return

        releaser = SentenceReleaser(
            prep.prompt.context_keys, policy=self._gen.uncited_sentence_policy
        )
        completion: Completion | None = None
        first_token: float | None = None
        first_sentence: float | None = None
        async with self._slots:
            with trace.stage(Stage.GENERATE):
                async with aclosing(stream_completion(self._llm, prep.prompt.messages)) as items:
                    async for item in items:
                        if isinstance(item, Completion):
                            completion = item
                            continue
                        if first_token is None:
                            first_token = trace.elapsed_ms()
                        for released in releaser.feed(item):
                            if first_sentence is None:
                                first_sentence = trace.elapsed_ms()
                            yield SentenceEvent(released)
        if completion is None:
            raise ProviderError("stream", "model stream ended without a final message")
        early = len(releaser.released)
        trace.add_usage(completion.usage)
        raw = releaser.text
        answer, verification = self._verify(prep.prompt, raw, completion, trace)
        for released in releaser.finish(answer):
            if first_sentence is None:
                first_sentence = trace.elapsed_ms()
            yield SentenceEvent(released)
        diverged = releaser.released != list(answer.sentences)
        if diverged:  # pragma: no cover - SentenceReleaser guarantees this; recover if not
            log.error("stream.diverged", streamed=len(releaser.released))
        final, verification = await self._repair(prep.prompt, raw, answer, verification, trace)
        if verification.repaired or diverged:
            yield RevisedEvent(final)
        outcome = self._outcome(final, prep, verification, trace)
        yield DoneEvent(outcome, StreamStats(first_token, first_sentence, early))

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

    async def _prepare(
        self,
        question: str,
        top_n: int | None,
        filters: Metadata | None,
        min_rerank_score: float | None,
        include_community: bool | None,
        tenant: str,
        history: Sequence[Turn],
        trace: TraceRecorder,
    ) -> _Prepared:
        """Rewrite a follow-up to stand alone, retrieve (per part, if the question splits),
        apply the abstention gate, and build the prompt. The prompt carries the question as
        asked, or as rewritten: never its parts, and never the conversation."""
        standalone: str | None = None
        if history:
            async with self._slots:
                standalone = await self._condenser.standalone(question, history, trace)
            question = standalone
        query = RetrievalQuery(
            text=question,
            top_n=top_n,
            filters=self.answer_filters(filters, include_community),
            tenant=tenant,
        )
        parts: Sequence[str] = [question]
        if self._gen.decompose_questions:
            async with self._slots:
                parts = await self._decomposer.parts(question, trace)
        if len(parts) > 1:
            slots: list[int] | None = None
            if self._gen.decompose_keep_whole:
                # The whole question stays the primary ranking: after every ranking's best,
                # it takes two passages per round and each part one. A split adds each
                # part's best passages without pushing out what the whole question found.
                slots = [2] + [1] * len(parts)
                parts = [question, *parts]
            retrieval = await self._retriever.retrieve_parts(query, parts, trace, slots=slots)
        else:
            retrieval = await self._retriever.retrieve(query, trace)
        threshold = self._abst.min_rerank_score if min_rerank_score is None else min_rerank_score
        reason = pre_generation_gate(
            retrieval, min_score=threshold, min_supporting=self._abst.min_supporting_chunks
        )
        if reason is not None:
            return _Prepared(retrieval, (), None, reason, standalone)
        context = select_context(
            retrieval.candidates,
            max_tokens=self._gen.max_context_tokens,
            min_score=self._gen.context_min_score,
            max_chunks=self._gen.max_context_chunks,
        )
        return _Prepared(retrieval, context, build_prompt(question, context), None, standalone)

    def _gated(self, prep: _Prepared, trace: TraceRecorder) -> AnswerOutcome:
        assert prep.gate is not None
        return self._outcome(abstain(prep.gate), prep, None, trace)

    def _verify(
        self, prompt: Prompt, raw: str, completion: Completion, trace: TraceRecorder
    ) -> tuple[GroundedAnswer, CitationVerification]:
        with trace.stage(Stage.VERIFY_CITATIONS):
            return verify_answer(
                raw,
                prompt.context_keys,
                policy=self._gen.uncited_sentence_policy,
                finish_reason=completion.finish_reason,
            )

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
            # Only passages shown in the repair call count as valid citations.
            candidate, checked = self._verify(shown, fixed.text, fixed, trace)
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
        prep: _Prepared,
        verification: CitationVerification | None,
        trace: TraceRecorder,
    ) -> AnswerOutcome:
        return AnswerOutcome(
            answer=answer,
            retrieval=prep.retrieval,
            context=prep.context,
            verification=verification,
            standalone_question=prep.standalone,
            trace=QueryTrace(
                request_id=trace.request_id,
                timings=tuple(trace.timings),
                usage=tuple(trace.usage),
                cost=self._pricing.estimate(trace.usage),
                total_ms=trace.elapsed_ms(),
            ),
        )
