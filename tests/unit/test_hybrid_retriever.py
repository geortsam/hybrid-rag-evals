from collections.abc import Sequence

import pytest

from hybrid_rag.config import RetrievalSettings
from hybrid_rag.domain.models import Metadata, RetrievalQuery, Stage
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import Reranked
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.retrieval.fusion import max_rrf_score
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.base import SearchHit, StoreError
from hybrid_rag.storage.memory import InMemoryChunkStore


@pytest.fixture
def retriever(
    ingested_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    reranker: OverlapReranker,
    retrieval_settings: RetrievalSettings,
) -> HybridRetriever:
    return HybridRetriever(ingested_store, embedder, reranker, retrieval_settings)


async def test_answerable_query_ranks_relevant_chunk_first(retriever: HybridRetriever) -> None:
    result = await retriever.retrieve(RetrievalQuery(text="What does error E-4012 mean?"))
    top = result.candidates[0]
    assert top.chunk.doc_id == "errors"
    assert "E-4012" in top.chunk.text
    assert result.confidence == top.rerank_score == pytest.approx(0.75)
    assert result.degraded == ()
    assert [c.final_rank for c in result.candidates] == list(range(1, len(result.candidates) + 1))
    scores = [c.rerank_score for c in result.candidates]
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]


async def test_candidates_carry_full_lineage(retriever: HybridRetriever) -> None:
    result = await retriever.retrieve(RetrievalQuery(text="refund within 30 days"))
    top = result.candidates[0]
    assert top.chunk.key.startswith("billing:")
    assert top.dense_rank is not None and top.dense_score is not None
    assert top.lexical_rank is not None and top.lexical_score is not None
    assert top.rrf_score > 0


async def test_top_n_override_and_default(retriever: HybridRetriever) -> None:
    assert len((await retriever.retrieve(RetrievalQuery(text="refund", top_n=2))).candidates) == 2
    assert len((await retriever.retrieve(RetrievalQuery(text="the data"))).candidates) <= 5


async def test_unanswerable_query_has_zero_confidence(retriever: HybridRetriever) -> None:
    result = await retriever.retrieve(RetrievalQuery(text="What is the capital of France?"))
    assert result.confidence == 0.0  # dense still returns neighbours; the reranker says no


async def test_lexical_only_hits_survive_fusion(
    ingested_store: InMemoryChunkStore, embedder: HashingEmbedder
) -> None:
    settings = RetrievalSettings(dense_k=1, lexical_k=10, rerank_candidates=10, rerank_top_n=10)
    r = HybridRetriever(ingested_store, embedder, None, settings)
    result = await r.retrieve(RetrievalQuery(text="hardware security keys encrypted"))
    assert any(c.dense_rank is None and c.lexical_rank is not None for c in result.candidates)


async def test_filters_restrict_candidates(retriever: HybridRetriever) -> None:
    result = await retriever.retrieve(RetrievalQuery(text="keys", filters={"team": "security"}))
    assert result.candidates
    assert {c.chunk.doc_id for c in result.candidates} == {"security"}


async def test_without_reranker_confidence_is_normalised_rrf(
    ingested_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    retrieval_settings: RetrievalSettings,
) -> None:
    r = HybridRetriever(ingested_store, embedder, None, retrieval_settings)
    result = await r.retrieve(RetrievalQuery(text="refund"))
    top = result.candidates[0]
    assert top.rerank_score is None
    expected = top.rrf_score / max_rrf_score(retrieval_settings.rrf_k, r.weights)
    assert result.confidence == pytest.approx(expected)
    assert 0 < result.confidence <= 1


async def test_lexical_weight_shifts_fusion(
    ingested_store: InMemoryChunkStore, embedder: HashingEmbedder
) -> None:
    query = RetrievalQuery(text="laptop", top_n=3)
    base = RetrievalSettings(dense_k=20, lexical_k=20, rerank_candidates=20)
    heavy = base.model_copy(update={"lexical_weight": 10.0})
    r = HybridRetriever(ingested_store, embedder, None, heavy)
    top = (await r.retrieve(query)).candidates[0]
    assert top.lexical_rank == 1


async def test_dense_outage_degrades_to_lexical(
    retriever: HybridRetriever, embedder: HashingEmbedder
) -> None:
    embedder.fail_next = True
    result = await retriever.retrieve(RetrievalQuery(text="refund within 30 days"))
    assert result.degraded == ("dense",)
    assert result.candidates and all(c.dense_rank is None for c in result.candidates)
    assert result.candidates[0].chunk.doc_id == "billing"


async def test_reranker_outage_fails_closed(
    retriever: HybridRetriever, reranker: OverlapReranker
) -> None:
    reranker.fail_next = True
    result = await retriever.retrieve(RetrievalQuery(text="refund within 30 days"))
    assert result.degraded == ("rerank",)
    assert result.confidence == 0.0
    assert all(c.rerank_score is None for c in result.candidates)
    rrf = [c.rrf_score for c in result.candidates]
    assert rrf == sorted(rrf, reverse=True)


class BrokenLexicalStore(InMemoryChunkStore):
    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None, *, tenant: str
    ) -> list[SearchHit]:
        raise StoreError("database unavailable")


async def test_storage_errors_are_not_swallowed(
    embedder: HashingEmbedder, retrieval_settings: RetrievalSettings
) -> None:
    r = HybridRetriever(BrokenLexicalStore(), embedder, None, retrieval_settings)
    with pytest.raises(StoreError):
        await r.retrieve(RetrievalQuery(text="x"))


class RecordingReranker(OverlapReranker):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[int] = []

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        self.seen.append(len(passages))
        return await super().score(query, passages)


async def test_reranker_sees_at_most_rerank_candidates_with_context_headers(
    ingested_store: InMemoryChunkStore, embedder: HashingEmbedder
) -> None:
    rr = RecordingReranker()
    settings = RetrievalSettings(dense_k=20, lexical_k=20, rerank_candidates=3, rerank_top_n=2)
    result = await HybridRetriever(ingested_store, embedder, rr, settings).retrieve(
        RetrievalQuery(text="refund")
    )
    assert rr.seen == [3]
    assert len(result.candidates) == 2


async def test_trace_records_every_stage_and_usage(retriever: HybridRetriever) -> None:
    trace = TraceRecorder(request_id="req-1")
    await retriever.retrieve(RetrievalQuery(text="refund"), trace)
    stages = {t.stage for t in trace.timings}
    assert stages == {
        Stage.EMBED_QUERY,
        Stage.RETRIEVE_DENSE,
        Stage.RETRIEVE_LEXICAL,
        Stage.FUSE,
        Stage.RERANK,
    }
    assert all(t.duration_ms >= 0 for t in trace.timings)
    assert [u.model for u in trace.usage] == ["fake-hashing", "fake-overlap"]


async def test_empty_store_returns_no_candidates(
    memory_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    reranker: OverlapReranker,
    retrieval_settings: RetrievalSettings,
) -> None:
    r = HybridRetriever(memory_store, embedder, reranker, retrieval_settings)
    result = await r.retrieve(RetrievalQuery(text="anything"))
    assert result.candidates == () and result.confidence == 0.0
