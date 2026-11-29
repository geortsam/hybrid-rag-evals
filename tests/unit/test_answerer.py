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
    assert {u.model for u in out.trace.usage} == {"fake-hashing", "fake-overlap", "fake-extractive"}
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
    out = await make(retriever, llm, citation_repair_attempts=0).answer(ANSWERABLE)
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

    answerer = make(
        retriever, ScriptedLLM(respond), max_context_tokens=64, citation_repair_attempts=0
    )
    out = await answerer.answer(ANSWERABLE)
    assert not out.answer.abstained
    assert "Laptops" not in out.answer.text
    assert out.verification is not None
    assert out.verification.statuses["onboarding:c0000"] is CitationStatus.NOT_IN_CONTEXT


async def test_reject_policy_from_settings(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(["Refunds go back to the card [billing:c0000]. Probably within a week."])
    answerer = make(retriever, llm, uncited_sentence_policy="reject", citation_repair_attempts=0)
    out = await answerer.answer(ANSWERABLE)
    assert out.answer.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED


async def test_truncated_generation_is_reported(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM(
        ["Refunds go back to the card [billing:c0000]. And then"], finish_reason="length"
    )
    out = await make(retriever, llm, citation_repair_attempts=0).answer(ANSWERABLE)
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


# ------------------------------------------------------------------ citation repair ---

SPLIT = "Refunds are handled by billing. They go to the original payment method [billing:c0000]."
FIXED = (
    "Refunds are handled by billing [billing:c0000]. "
    "They go to the original payment method [billing:c0000]."
)
DROPPED = "They go to the original payment method [billing:c0000]."


async def test_uncited_sentences_are_repaired(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM([SPLIT, FIXED])
    out = await make(retriever, llm).answer(ANSWERABLE)
    assert out.answer.text == FIXED
    v = out.verification
    assert v is not None and v.repaired and v.repair_attempts == 1
    assert v.dropped_sentences == 0 and v.clean
    repair = llm.calls[1]
    assert [m.role for m in repair] == ["system", "user", "assistant", "user"]
    assert repair[0] == llm.calls[0][0] and repair[2].content == SPLIT
    original = [k for k, _ in parse_user_message(llm.calls[0][1].content)[1]]
    shown = [k for k, _ in parse_user_message(repair[1].content)[1]]
    # The answer cites billing:c0000; the repair sees that plus the two top-ranked passages.
    assert shown == [k for i, k in enumerate(original) if i < 2 or k == "billing:c0000"]
    assert parse_user_message(repair[1].content)[0] == ANSWERABLE
    assert "- Refunds are handled by billing." in repair[3].content
    assert "They go to" not in repair[3].content  # only the uncited sentence is listed
    stages = [t.stage for t in out.trace.timings]
    assert stages.count(Stage.REPAIR_CITATIONS) == 1 and stages.count(Stage.VERIFY_CITATIONS) == 2
    assert sum(1 for u in out.trace.usage if u.model == "fake-scripted") == 2


@pytest.mark.parametrize(
    "repair",
    [
        "Insufficient evidence in the provided documents",  # would turn an answer into a refusal
        "Billing handles refunds. They go back to the card [billing:c0000].",  # no fewer drops
    ],
)
async def test_a_repair_that_is_not_better_is_discarded(
    retriever: HybridRetriever, repair: str
) -> None:
    out = await make(retriever, ScriptedLLM([SPLIT, repair])).answer(ANSWERABLE)
    assert out.answer.text == DROPPED
    v = out.verification
    assert v is not None and v.repair_attempts == 1 and not v.repaired
    assert v.dropped_sentences == 1


async def test_a_failed_repair_call_serves_the_verified_answer(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM([SPLIT])  # the repair call raises ProviderError: responses exhausted
    out = await make(retriever, llm).answer(ANSWERABLE)
    assert out.answer.text == DROPPED
    assert out.verification is not None
    assert out.verification.repair_attempts == 1 and not out.verification.repaired


async def test_repair_runs_only_when_sentences_would_be_dropped(
    retriever: HybridRetriever,
) -> None:
    clean = ScriptedLLM([DROPPED])
    await make(retriever, clean).answer(ANSWERABLE)
    assert len(clean.calls) == 1

    refused = ScriptedLLM(["Billing handles it. Insufficient evidence in the provided documents"])
    out = await make(retriever, refused).answer(ANSWERABLE)
    assert len(refused.calls) == 1  # an explicit refusal is respected, not argued with
    assert out.answer.abstention_reason is AbstentionReason.MODEL_ABSTAINED

    disabled = ScriptedLLM([SPLIT])
    out = await make(retriever, disabled, citation_repair_attempts=0).answer(ANSWERABLE)
    assert len(disabled.calls) == 1
    assert out.verification is not None and out.verification.repair_attempts == 0


async def test_repair_can_rescue_an_answer_under_the_reject_policy(
    retriever: HybridRetriever,
) -> None:
    llm = ScriptedLLM([SPLIT, FIXED])
    out = await make(retriever, llm, uncited_sentence_policy="reject").answer(ANSWERABLE)
    assert not out.answer.abstained and out.answer.text == FIXED
    assert out.verification is not None and out.verification.repaired


async def test_repairs_continue_from_the_latest_answer_up_to_the_limit(
    retriever: HybridRetriever,
) -> None:
    two = "A holds. B holds. C holds [billing:c0000]."
    one = "A holds [billing:c0000]. B holds. C holds [billing:c0000]."
    fixed = "A holds [billing:c0000]. B holds [billing:c0000]. C holds [billing:c0000]."

    llm = ScriptedLLM([two, one, fixed])
    out = await make(retriever, llm, citation_repair_attempts=2).answer(ANSWERABLE)
    assert out.answer.text == fixed and len(llm.calls) == 3
    assert llm.calls[2][2].content == one  # the second repair builds on the first
    assert out.verification is not None and out.verification.repair_attempts == 2

    capped = ScriptedLLM([two, one, fixed])
    out = await make(retriever, capped).answer(ANSWERABLE)  # default: one attempt
    assert len(capped.calls) == 2
    assert out.verification is not None and out.verification.repaired
    assert out.verification.dropped_sentences == 1


class HiddenCiter:
    """First answer leaves a sentence uncited; the repair cites a passage it was not shown."""

    def __init__(self) -> None:
        self.original: list[str] = []

    def __call__(self, messages: Sequence[ChatMessage]) -> str:
        shown = [k for k, _ in parse_user_message(messages[1].content)[1]]
        if len(messages) == 2:
            self.original = shown
            return f"Billing handles refunds. They go back [{shown[0]}]."
        hidden = next(k for k in self.original if k not in shown)
        return f"Billing handles refunds [{hidden}]. They go back [{shown[0]}]."


async def test_a_repair_may_only_cite_passages_it_was_shown(retriever: HybridRetriever) -> None:
    respond = HiddenCiter()
    llm = ScriptedLLM(respond)
    out = await make(retriever, llm, citation_repair_extra_sources=1).answer(ANSWERABLE)
    assert len(respond.original) > 2  # the trim really hid some passages
    v = out.verification
    assert v is not None and v.repair_attempts == 1 and not v.repaired  # hidden id rejected
    assert "Billing handles refunds" not in out.answer.text


async def test_repair_can_be_given_the_full_context(retriever: HybridRetriever) -> None:
    llm = ScriptedLLM([SPLIT, FIXED])
    await make(retriever, llm, citation_repair_extra_sources=50).answer(ANSWERABLE)
    assert llm.calls[1][:2] == llm.calls[0]
