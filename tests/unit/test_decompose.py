"""Question decomposition: parsing, the decomposer, per-part retrieval and the merge."""

from collections.abc import Sequence

import httpx
import pytest

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.config import AbstentionSettings, GenerationSettings, RetrievalSettings, Settings
from hybrid_rag.domain.models import (
    ChunkingConfig,
    DocumentIn,
    RetrievalComponent,
    RetrievalQuery,
    RetrievalResult,
    ScoredChunk,
    Stage,
)
from hybrid_rag.generation.answerer import GroundedAnswerer
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM, split_question
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage
from hybrid_rag.retrieval.decompose import DECOMPOSE_MARKER, QueryDecomposer, parse_parts
from hybrid_rag.retrieval.hybrid import HybridRetriever, interleave_parts
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import DIMS, PRICING_FILE, scored_chunk

QUESTION = "Requests fail with error E-4012 on the API. Who creates replacement tokens?"
PARTS = ["Requests fail with error E-4012 on the API.", "Who creates replacement tokens?"]
# Three passages match the error part strongly; the token passage only matches the second.
DOCS = [
    DocumentIn(doc_id="errors", title="Errors", text="Error E-4012 means API requests fail."),
    DocumentIn(doc_id="faq", title="FAQ", text="API requests fail with error E-4012 sometimes."),
    DocumentIn(doc_id="status", title="Status", text="Requests to the API fail on error E-4012."),
    DocumentIn(doc_id="tokens", title="Tokens", text="Admins creates replacement tokens."),
]
CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
SETTINGS = RetrievalSettings(dense_k=10, lexical_k=10, rerank_candidates=10, rerank_top_n=3)


# ------------------------------------------------------------------ parsing ---


@pytest.mark.parametrize(
    ("reply", "parts"),
    [
        (
            '["What does E-17 mean?", "Who restarts exports?"]',
            ["What does E-17 mean?", "Who restarts exports?"],
        ),
        ('Sure:\n```json\n["a b", "c d"]\n```', ["a b", "c d"]),
        ('["Same", "same", "  spaced   out  "]', ["Same", "spaced out"]),
        ('["one", 2, null, "three"]', ["one", "three"]),
        ('["a", "b", "c", "d"]', ["a", "b", "c"]),
        ("no array here", []),
        ("[not json", []),
        ('{"parts": ["a"]}', ["a"]),  # lenient: an array wrapped in an object still counts
    ],
)
def test_parse_parts(reply: str, parts: list[str]) -> None:
    assert parse_parts(reply, max_parts=3) == parts


async def test_the_decomposer_falls_back_to_the_whole_question() -> None:
    trace = TraceRecorder()
    split = QueryDecomposer(ScriptedLLM(['["part one", "part two"]']))
    assert await split.parts("q", trace) == ["part one", "part two"]
    assert Stage.DECOMPOSE in [t.stage for t in trace.timings] and trace.usage
    # One part: the original question, not the model's rewording of it.
    assert await QueryDecomposer(ScriptedLLM(['["reworded"]'])).parts("orig", trace) == ["orig"]
    assert await QueryDecomposer(ScriptedLLM(["garbage"])).parts("orig", trace) == ["orig"]
    failing = ScriptedLLM(["unused"])
    failing.fail_with = ProviderError("fake", "down")
    assert await QueryDecomposer(failing).parts("orig", trace) == ["orig"]
    capped = QueryDecomposer(ScriptedLLM(['["a", "b", "c"]']), max_parts=2)
    assert await capped.parts("orig", trace) == ["a", "b"]


def test_the_offline_model_splits_sentences_and_and_clauses() -> None:
    assert split_question(QUESTION) == PARTS
    assert split_question("Which plan has SSO, and how is that plan priced?") == [
        "Which plan has SSO",
        "how is that plan priced?",
    ]
    assert split_question("Which plan has SSO, and how much?") == [  # one content word: no split
        "Which plan has SSO, and how much?"
    ]
    assert split_question("How long are invoices kept?") == ["How long are invoices kept?"]


async def test_the_offline_model_answers_the_decomposition_prompt() -> None:
    from hybrid_rag.retrieval.decompose import decompose_messages

    reply = await ExtractiveLLM().complete(decompose_messages(QUESTION))
    assert parse_parts(reply.text, 3) == PARTS
    assert decompose_messages("q")[0].content.startswith(DECOMPOSE_MARKER)


# ------------------------------------------------------------------ merge ---


def _result(
    keys: Sequence[tuple[str, int]],
    confidence: float,
    degraded: tuple[RetrievalComponent, ...] = (),
) -> RetrievalResult:
    candidates = tuple(
        scored_chunk(doc, ordinal, rank=i, rerank=round(1 - i / 10, 2))
        for i, (doc, ordinal) in enumerate(keys, start=1)
    )
    return RetrievalResult(
        query=RetrievalQuery(text="x"),
        candidates=candidates,
        confidence=confidence,
        degraded=degraded,
    )


def test_interleave_takes_turns_and_skips_repeats() -> None:
    a = _result([("a", 0), ("shared", 0), ("a", 1)], 0.4)
    b = _result([("shared", 0), ("b", 0), ("b", 1)], 0.7, degraded=("dense",))
    merged = interleave_parts(RetrievalQuery(text="q"), ["pa", "pb"], [a, b], top_n=5)
    assert [c.chunk.key for c in merged.candidates] == [
        "a:c0000",
        "shared:c0000",
        "a:c0001",  # a's next is a repeat, so a moves on
        "b:c0000",
        "b:c0001",
    ]
    assert [c.final_rank for c in merged.candidates] == [1, 2, 3, 4, 5]
    assert [c.subquery for c in merged.candidates] == [0, 1, 0, 1, 1]
    assert merged.confidence == 0.7 and merged.degraded == ("dense",)
    assert merged.subqueries == ("pa", "pb") and merged.query.text == "q"
    assert len(interleave_parts(RetrievalQuery(text="q"), ["pa", "pb"], [a, b], 2).candidates) == 2


def test_weighted_rounds_start_with_every_ranking_s_best() -> None:
    whole = _result([("w", 0), ("w", 1), ("w", 2), ("w", 3)], 0.6)
    part = _result([("p", 0), ("p", 1)], 0.3)
    merged = interleave_parts(RetrievalQuery(text="q"), ["q", "p"], [whole, part], 6, slots=[2, 1])
    assert [c.chunk.key for c in merged.candidates] == [
        "w:c0000",
        "p:c0000",  # first round: one each, so the part's best is always near the top
        "w:c0001",
        "w:c0002",  # then the whole question takes two per round
        "p:c0001",
        "w:c0003",
    ]


# ------------------------------------------------------------------ end to end ---


@pytest.fixture
async def retriever() -> HybridRetriever:
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(DIMS)
    await IngestionPipeline(store, embedder, CHUNKING).ingest(DOCS)
    return HybridRetriever(store, embedder, OverlapReranker(), SETTINGS)


def _docs(candidates: Sequence[ScoredChunk]) -> list[str]:
    return [c.chunk.doc_id for c in candidates]


async def test_per_part_search_brings_back_the_second_part(retriever: HybridRetriever) -> None:
    query = RetrievalQuery(text=QUESTION)
    whole = await retriever.retrieve(query)
    assert "tokens" not in _docs(whole.candidates)  # the error part crowds it out
    split = await retriever.retrieve_parts(query, PARTS)
    assert _docs(split.candidates)[1] == "tokens"  # the second part's best, right after the first's
    assert split.subqueries == tuple(PARTS)
    assert {c.subquery for c in split.candidates} == {0, 1}


def _answerer(retriever: HybridRetriever, llm: object, decompose: bool) -> GroundedAnswerer:
    return GroundedAnswerer(
        retriever,
        llm,  # type: ignore[arg-type]
        generation=GenerationSettings(
            decompose_questions=decompose, max_context_chunks=3, citation_repair_attempts=0
        ),
        abstention=AbstentionSettings(min_rerank_score=0.2),
        pricing=PriceTable.load(PRICING_FILE),
    )


def _shown(messages: Sequence[ChatMessage]) -> list[str]:
    user = next(m.content for m in messages if m.role == "user")
    return [key.split(":")[0] for key, _ in parse_user_message(user)[1]]


async def test_the_answer_sees_passages_for_every_part(retriever: HybridRetriever) -> None:
    answer = "Error E-4012 means API requests fail [errors:c0000]."
    llm = ScriptedLLM(['["' + PARTS[0] + '", "' + PARTS[1] + '"]', answer])
    out = await _answerer(retriever, llm, decompose=True).answer(QUESTION)
    assert len(llm.calls) == 2 and llm.calls[0][0].content.startswith(DECOMPOSE_MARKER)
    assert "tokens" in _shown(llm.calls[1])
    assert parse_user_message(llm.calls[1][-1].content)[0] == QUESTION  # the original question
    assert out.retrieval.subqueries == (QUESTION, *PARTS)  # the whole question leads
    stages = [t.stage for t in out.trace.timings]
    assert Stage.DECOMPOSE in stages and stages.count(Stage.RERANK) == 3

    plain = ScriptedLLM([answer])
    out = await _answerer(retriever, plain, decompose=False).answer(QUESTION)
    assert len(plain.calls) == 1 and "tokens" not in _shown(plain.calls[0])
    assert out.retrieval.subqueries == ()


async def test_a_question_that_does_not_split_is_searched_as_before(
    retriever: HybridRetriever,
) -> None:
    answer = "Admins creates replacement tokens [tokens:c0000]."
    single = ScriptedLLM(['["Who creates tokens?"]', answer])
    out = await _answerer(retriever, single, decompose=True).answer("Who creates tokens?")
    off = ScriptedLLM([answer])
    base = await _answerer(retriever, off, decompose=False).answer("Who creates tokens?")
    assert single.calls[1] == off.calls[0]  # identical prompt: one part changes nothing
    assert out.answer == base.answer and out.retrieval.subqueries == ()


async def test_the_api_reports_the_parts() -> None:
    settings = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": CHUNKING.model_dump(),
            "generation": {"decompose_questions": True},
            "abstention": {"min_rerank_score": 0.2},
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
    await container.ingestion.ingest(DOCS)
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        body = (await client.post("/v1/query", json={"question": QUESTION})).json()
        stream = (await client.post("/v1/query/stream", json={"question": QUESTION})).text
    assert body["subqueries"] == [QUESTION, *PARTS]
    found_by = {source["subquery"] for source in body["sources"]}
    assert found_by <= set(range(len(body["subqueries"])))
    assert found_by - {0}, "some passages came from the parts' own searches"
    assert '"subqueries": ' not in stream and '"subqueries":[' in stream.replace(" ", "")
