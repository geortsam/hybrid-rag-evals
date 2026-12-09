"""Follow-up questions: the rewrite, the answerer around it, and the API."""

from collections.abc import Sequence

import httpx
import pytest

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.config import AbstentionSettings, GenerationSettings, RetrievalSettings, Settings
from hybrid_rag.domain.models import ChunkingConfig, DocumentIn, Stage
from hybrid_rag.generation.answerer import GroundedAnswerer, RetrievalEvent
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM, condense_follow_up
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage
from hybrid_rag.retrieval.condense import (
    CONDENSE_MARKER,
    QuestionCondenser,
    Turn,
    condense_messages,
    parse_standalone,
)
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import DIMS, PRICING_FILE

DOCS = [
    DocumentIn(
        doc_id="plans",
        title="Plans",
        text="Single sign-on is included in the Business and Enterprise plans.",
    ),
    DocumentIn(
        doc_id="pricing",
        title="Pricing",
        text="The Business plan costs 40 dollars per seat each month.",
    ),
]
FIRST = Turn(
    question="Which plans include single sign-on?",
    answer="Single sign-on is included in the Business and Enterprise plans [plans:c0000].",
)
FOLLOW_UP = "How much does the Business plan cost?"
CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")


# ------------------------------------------------------------------ the rewrite ---


@pytest.mark.parametrize(
    ("reply", "standalone"),
    [
        ("How much does the Business plan cost?", "How much does the Business plan cost?"),
        ('"How much is Business?"\n\nI replaced "it".', "How much is Business?"),
        ("Follow-up: How much is Business?", "How much is Business?"),
        ("Standalone question: x?", "x?"),
        ("   \n  ", None),
        ("a" * 4001, None),
    ],
)
def test_the_reply_is_one_question(reply: str, standalone: str | None) -> None:
    assert parse_standalone(reply) == standalone


def test_the_prompt_holds_the_conversation_without_citations() -> None:
    long = Turn(question="Q?", answer="word " * 400)
    messages = condense_messages("and the cheaper one?", [FIRST, long])
    assert messages[0].content.startswith(CONDENSE_MARKER)
    user = messages[1].content
    assert "[plans:c0000]" not in user  # citations are noise for the rewrite
    assert "User: Which plans include single sign-on?" in user
    assert user.endswith("Follow-up: and the cheaper one?")
    assert len(user) < 1000 and "…" in user  # long answers are clipped


async def test_no_history_costs_no_call() -> None:
    llm = ScriptedLLM(["never used"])
    condenser = QuestionCondenser(llm)
    assert await condenser.standalone(FOLLOW_UP, [], TraceRecorder()) == FOLLOW_UP
    assert llm.calls == []


async def test_only_the_latest_turns_are_sent() -> None:
    llm = ScriptedLLM(["rewritten?"])
    trace = TraceRecorder()
    turns = [Turn(question=f"Question {i}?", answer=f"Answer {i}.") for i in range(6)]
    assert await QuestionCondenser(llm, max_turns=2).standalone("and?", turns, trace) == (
        "rewritten?"
    )
    sent = llm.calls[0][1].content
    assert "Question 3?" not in sent and "Question 4?" in sent and "Question 5?" in sent
    assert [t.stage for t in trace.timings] == [Stage.CONDENSE]
    assert trace.usage[0].model == "fake-scripted"


async def test_a_failed_rewrite_keeps_the_question() -> None:
    llm = ScriptedLLM(["unused"])
    llm.fail_with = ProviderError("llm", "down")
    condenser = QuestionCondenser(llm)
    assert await condenser.standalone("and?", [FIRST], TraceRecorder()) == "and?"
    empty = QuestionCondenser(ScriptedLLM([" "]))
    assert await empty.standalone("and?", [FIRST], TraceRecorder()) == "and?"


def test_the_fake_model_rewrites_short_follow_ups() -> None:
    conversation = condense_messages("and the price?", [FIRST])[1].content
    assert condense_follow_up(conversation) == (
        "and the price: Which plans include single sign-on?"
    )
    standalone = condense_messages(FOLLOW_UP, [FIRST])[1].content
    assert condense_follow_up(standalone) == FOLLOW_UP


# ------------------------------------------------------------------ the answerer ---


async def answerer(llm: ScriptedLLM | ExtractiveLLM) -> GroundedAnswerer:
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(DIMS)
    await IngestionPipeline(store, embedder, CHUNKING).ingest(DOCS)
    retriever = HybridRetriever(
        store,
        embedder,
        OverlapReranker(),
        RetrievalSettings(dense_k=10, lexical_k=10, rerank_candidates=10, rerank_top_n=3),
    )
    return GroundedAnswerer(
        retriever,
        llm,
        generation=GenerationSettings(),
        abstention=AbstentionSettings(min_rerank_score=0.1),
        pricing=PriceTable.load(PRICING_FILE),
    )


def scripted(messages: Sequence[ChatMessage]) -> str:
    if messages[0].content.startswith(CONDENSE_MARKER):
        return FOLLOW_UP
    _, sources = parse_user_message(messages[-1].content)
    key = next(k for k, text in sources if "40 dollars" in text)
    return f"The Business plan costs 40 dollars per seat each month [{key}]."


async def test_a_follow_up_is_searched_and_answered_as_rewritten() -> None:
    llm = ScriptedLLM(scripted)
    outcome = await (await answerer(llm)).answer("and how much is it?", history=[FIRST])
    assert outcome.standalone_question == FOLLOW_UP
    assert outcome.retrieval.query.text == FOLLOW_UP
    assert outcome.answer.citations[0].doc_id == "pricing"
    prompt = llm.calls[1][-1].content
    question, _ = parse_user_message(prompt)
    assert question == FOLLOW_UP
    # Earlier answers help to understand the question; they never reach the answer prompt.
    assert FIRST.question not in prompt and "Conversation" not in prompt
    assert Stage.CONDENSE in [t.stage for t in outcome.trace.timings]


async def test_without_history_nothing_is_rewritten() -> None:
    llm = ScriptedLLM(scripted)
    outcome = await (await answerer(llm)).answer(FOLLOW_UP)
    assert outcome.standalone_question is None
    assert len(llm.calls) == 1  # just the answer


async def test_the_stream_says_what_was_searched_first() -> None:
    llm = ScriptedLLM(scripted)
    events = (await answerer(llm)).answer_stream("and how much is it?", history=[FIRST])
    first = await anext(events)
    assert isinstance(first, RetrievalEvent) and first.standalone_question == FOLLOW_UP
    await events.aclose()


# ------------------------------------------------------------------ the API ---


async def test_history_over_http() -> None:
    settings = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
        }
    )
    container = Container.assemble(
        settings,
        store=InMemoryChunkStore(),
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        docs = {"documents": [d.model_dump(mode="json") for d in DOCS]}
        assert (await client.post("/v1/ingest?wait=true", json=docs)).status_code == 200
        history = [{"question": FIRST.question, "answer": FIRST.answer}]
        body = {"question": "and the cost?", "history": history}
        r = await client.post("/v1/query", json=body)
        assert r.status_code == 200, r.text
        assert (
            r.json()["standalone_question"] == "and the cost: Which plans include single sign-on?"
        )

        streamed = await client.post("/v1/query/stream", json=body)
        assert '"standalone_question":"and the cost: Which plans' in streamed.text

        plain = await client.post("/v1/query", json={"question": FOLLOW_UP})
        assert plain.json()["standalone_question"] is None

        too_long = {"question": "and?", "history": history * 21}
        assert (await client.post("/v1/query", json=too_long)).status_code == 422
