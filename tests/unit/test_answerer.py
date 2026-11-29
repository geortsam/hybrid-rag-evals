import asyncio
from collections.abc import Sequence

import pytest

from hybrid_rag.config import AbstentionSettings, GenerationSettings, RetrievalSettings
from hybrid_rag.domain.models import AbstentionReason, CitationStatus, Stage
from hybrid_rag.generation.answerer import GroundedAnswerer
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage, Completion, LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import PRICING_FILE

ANSWERABLE = "When are refunds issued to the payment method?"
UNANSWERABLE = "What is the capital of France?"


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


async def test_answerable_question_gets_a_verified_cited_answer(
    retriever: HybridRetriever,
) -> None:
    llm = ExtractiveLLM()
    out = await make(retriever, llm).answer(ANSWERABLE)
    assert not out.answer.abstained
    assert "Refunds are issued to the original payment method" in out.answer.text
    assert [c.key for c in out.answer.citations] == ["billing:c0000"]
    assert out.verification is not None and out.verification.clean
    assert "billing:c0000" in {c.chunk.key for c in out.context}
    stages = [t.stage for t in out.trace.timings]
    assert Stage.GENERATE in stages and Stage.VERIFY_CITATIONS in stages
    assert {u.model for u in out.trace.usage} == {"fake-hashing", "fake-extractive"}
    assert out.trace.cost.priced and out.trace.cost.usd == 0.0
    assert out.trace.total_ms >= max(t.duration_ms for t in out.trace.timings)


async def test_low_confidence_abstains_without_calling_the_model(
    retriever: HybridRetriever,
) -> None:
    llm = ExtractiveLLM()
    out = await make(retriever, llm).answer(UNANSWERABLE)
    assert out.answer.abstained
    assert out.answer.abstention_reason is AbstentionReason.LOW_RETRIEVAL_CONFIDENCE
    assert llm.calls == 0
    assert out.verification is None and out.context == ()
    assert Stage.GENERATE not in {t.stage for t in out.trace.timings}


async def test_threshold_override_lets_the_model_decide(retriever: HybridRetriever) -> None:
    llm = ExtractiveLLM()
    out = await make(retriever, llm).answer(UNANSWERABLE, min_rerank_score=0.0)
    assert llm.calls == 1
    assert out.answer.abstention_reason is AbstentionReason.MODEL_ABSTAINED


async def test_hallucinated_citations_abstain(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(["Refunds are instant [refunds:c0042]."])
    out = await make(retriever, llm).answer(ANSWERABLE)
    assert out.answer.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED
    assert out.verification is not None
    assert out.verification.statuses == {"refunds:c0042": CitationStatus.NOT_IN_CONTEXT}


async def test_citing_a_stored_chunk_that_was_not_in_the_prompt_is_rejected(
    retriever: HybridRetriever,
) -> None:
    def respond(messages: Sequence[ChatMessage]) -> str:
        _, sources = parse_user_message(messages[-1].content)
        assert "onboarding:c0000" not in {k for k, _ in sources}
        top = sources[0][0]
        return (
            f"Refunds go to the original method [{top}]. Laptops arrive day one [onboarding:c0000]."
        )

    out = await make(retriever, ScriptedLLM(respond), max_context_tokens=64).answer(ANSWERABLE)
    assert not out.answer.abstained
    assert "Laptops" not in out.answer.text
    assert out.verification is not None
    assert out.verification.statuses["onboarding:c0000"] is CitationStatus.NOT_IN_CONTEXT


async def test_reject_policy_from_settings(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(["Refunds go back to the card [billing:c0000]. Probably within a week."])
    out = await make(retriever, llm, uncited_sentence_policy="reject").answer(ANSWERABLE)
    assert out.answer.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED


async def test_truncated_generation_is_reported(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(
        ["Refunds go back to the card [billing:c0000]. And then"], finish_reason="length"
    )
    out = await make(retriever, llm).answer(ANSWERABLE)
    assert out.verification is not None and out.verification.finish_reason == "length"
    assert out.answer.text == "Refunds go back to the card [billing:c0000]."


async def test_provider_failures_propagate(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(["unused"])
    llm.fail_with = ProviderError("fake", "503 from upstream")
    with pytest.raises(ProviderError):
        await make(retriever, llm).answer(ANSWERABLE)


class SlowLLM:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    @property
    def model(self) -> str:
        return "slow"

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        inner = await ExtractiveLLM(model="slow").complete(messages)
        return inner


async def test_generation_concurrency_is_bounded(retriever: HybridRetriever) -> None:
    llm = SlowLLM()
    answerer = make(retriever, llm, max_concurrency=2)
    outs = await asyncio.gather(*(answerer.answer(ANSWERABLE) for _ in range(6)))
    assert llm.peak == 2
    assert all(not o.answer.abstained for o in outs)
    assert all(not o.trace.cost.priced for o in outs)  # "slow" is not in the price table
