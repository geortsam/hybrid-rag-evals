"""GroundedAnswerer.answer_stream: same answer as answer(), delivered sentence by sentence."""

import asyncio
from collections.abc import Sequence
from contextlib import aclosing

import pytest

from hybrid_rag.config import AbstentionSettings, GenerationSettings, RetrievalSettings
from hybrid_rag.domain.models import AbstentionReason, Stage
from hybrid_rag.generation.answerer import (
    DoneEvent,
    GroundedAnswerer,
    RetrievalEvent,
    RevisedEvent,
    SentenceEvent,
    StreamEvent,
)
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage, Completion, LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import PRICING_FILE

ANSWERABLE = "When are refunds issued to the payment method?"
UNANSWERABLE = "What is the capital of France?"
TWO = (
    "Refunds are issued to the original payment method [billing:c0000]. "
    "They take five business days [billing:c0000]. Thanks"
)
CLEAN = TWO.removesuffix(" Thanks")
SPLIT = "Refunds are handled by billing. They go to the original payment method [billing:c0000]."
FIXED = (
    "Refunds are handled by billing [billing:c0000]. "
    "They go to the original payment method [billing:c0000]."
)


@pytest.fixture
def retriever(
    ingested_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    reranker: OverlapReranker,
    retrieval_settings: RetrievalSettings,
) -> HybridRetriever:
    return HybridRetriever(ingested_store, embedder, reranker, retrieval_settings)


def make(retriever: HybridRetriever, llm: LLMProvider, **gen: object) -> GroundedAnswerer:
    return GroundedAnswerer(
        retriever,
        llm,
        generation=GenerationSettings.model_validate(gen),
        abstention=AbstentionSettings(min_rerank_score=0.35),
        pricing=PriceTable.load(PRICING_FILE),
    )


async def collect(answerer: GroundedAnswerer, question: str) -> list[StreamEvent]:
    return [e async for e in answerer.answer_stream(question)]


def done(events: list[StreamEvent]) -> DoneEvent:
    last = events[-1]
    assert isinstance(last, DoneEvent)
    return last


def sentences(events: list[StreamEvent]) -> list[SentenceEvent]:
    return [e for e in events if isinstance(e, SentenceEvent)]


@pytest.mark.parametrize(
    "llm_factory",
    [ExtractiveLLM, lambda: ScriptedLLM(lambda _: TWO), lambda: ScriptedLLM([SPLIT, FIXED])],
)
async def test_streamed_answer_equals_the_plain_answer(
    retriever: HybridRetriever, llm_factory: object
) -> None:
    assert callable(llm_factory)
    plain = await make(retriever, llm_factory()).answer(ANSWERABLE)
    events = await collect(make(retriever, llm_factory()), ANSWERABLE)
    out = done(events).outcome
    assert out.answer == plain.answer
    assert out.verification == plain.verification
    assert out.context == plain.context
    assert [t.stage for t in out.trace.timings] == [t.stage for t in plain.trace.timings]
    assert [u.model for u in out.trace.usage] == [u.model for u in plain.trace.usage]


async def test_event_order_and_early_release(retriever: HybridRetriever) -> None:
    events = await collect(make(retriever, ScriptedLLM(lambda _: TWO)), ANSWERABLE)
    assert isinstance(events[0], RetrievalEvent) and events[0].generating
    assert events[0].context == done(events).outcome.context
    streamed = sentences(events)
    assert [s.released.sentence for s in streamed] == list(done(events).outcome.answer.sentences)
    assert "".join(s.released.separator + s.released.sentence.text for s in streamed) == (
        done(events).outcome.answer.text
    )
    stats = done(events).stats
    assert stats.sentences == 2  # both went out while "Thanks" was still being generated
    assert stats.first_token_ms is not None and stats.first_sentence_ms is not None
    assert stats.first_token_ms <= stats.first_sentence_ms
    assert not any(isinstance(e, RevisedEvent) for e in events)


async def test_gate_abstention_streams_no_sentences(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(["unused"])
    events = await collect(make(retriever, llm), UNANSWERABLE)
    assert len(events) == 2
    assert isinstance(events[0], RetrievalEvent) and not events[0].generating
    answer = done(events).outcome.answer
    assert (
        answer.abstained and answer.abstention_reason == AbstentionReason.LOW_RETRIEVAL_CONFIDENCE
    )
    assert llm.calls == []


async def test_a_repair_is_sent_as_a_revision(retriever: HybridRetriever) -> None:
    events = await collect(make(retriever, ScriptedLLM([SPLIT, FIXED])), ANSWERABLE)
    # Only the cited sentence streams; the repair then re-cites the other one.
    assert [s.released.sentence.text for s in sentences(events)] == [
        "They go to the original payment method [billing:c0000]."
    ]
    revised = [e for e in events if isinstance(e, RevisedEvent)]
    assert len(revised) == 1 and revised[0].answer.text == FIXED
    assert done(events).outcome.answer.text == FIXED
    v = done(events).outcome.verification
    assert v is not None and v.repaired
    assert Stage.REPAIR_CITATIONS in [t.stage for t in done(events).outcome.trace.timings]


async def test_model_abstention_streams_nothing(retriever: HybridRetriever) -> None:
    from hybrid_rag.domain.models import ABSTENTION_MESSAGE

    events = await collect(make(retriever, ScriptedLLM([ABSTENTION_MESSAGE])), ANSWERABLE)
    assert sentences(events) == []
    assert done(events).outcome.answer.abstention_reason == AbstentionReason.MODEL_ABSTAINED


async def test_reject_policy_streams_only_at_the_end(retriever: HybridRetriever) -> None:
    answerer = make(retriever, ScriptedLLM(lambda _: CLEAN), uncited_sentence_policy="reject")
    events = await collect(answerer, ANSWERABLE)
    assert done(events).stats.sentences == 0
    assert len(sentences(events)) == 2  # released after the whole answer verified


async def test_a_mid_stream_failure_raises_after_the_sentences_so_far(
    retriever: HybridRetriever,
) -> None:
    llm = ScriptedLLM(lambda _: TWO)
    llm.fail_mid_stream = ProviderError("fake", "connection reset")
    got: list[StreamEvent] = []

    async def consume() -> None:
        async for event in make(retriever, llm).answer_stream(ANSWERABLE):
            got.append(event)

    with pytest.raises(ProviderError, match="connection reset"):
        await consume()
    assert isinstance(got[0], RetrievalEvent)
    assert not any(isinstance(e, DoneEvent) for e in got)
    assert llm.open_streams == 0


async def test_closing_early_closes_the_model_stream_and_frees_the_slot(
    retriever: HybridRetriever,
) -> None:
    llm = ScriptedLLM(lambda _: TWO)
    answerer = make(retriever, llm, max_concurrency=1)
    async with aclosing(answerer.answer_stream(ANSWERABLE)) as events:
        async for event in events:
            if isinstance(event, SentenceEvent):
                assert llm.open_streams == 1
                break  # the client went away mid-answer
    assert llm.open_streams == 0
    # The only generation slot is free again: a second answer does not wait.
    out = await asyncio.wait_for(answerer.answer(ANSWERABLE), timeout=5)
    assert not out.answer.abstained


class CompleteOnly:
    """A provider without stream(): the answer arrives in one piece."""

    model = "complete-only"

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        return await ScriptedLLM(lambda _: TWO, model=self.model).complete(messages)


async def test_providers_without_streaming_still_work(retriever: HybridRetriever) -> None:
    plain = await make(retriever, CompleteOnly()).answer(ANSWERABLE)
    events = await collect(make(retriever, CompleteOnly()), ANSWERABLE)
    assert len(sentences(events)) == 2  # all at once, when the whole answer arrives
    assert done(events).outcome.answer == plain.answer
