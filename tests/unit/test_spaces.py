"""Embedding spaces in memory: the router, and a full model switch while serving."""

import asyncio

import httpx
import pytest

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.config import RetrievalSettings, Settings
from hybrid_rag.domain.models import (
    ChunkingConfig,
    DocumentIn,
    RetrievalQuery,
    SpaceSpec,
    TokenUsage,
)
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import Embeddings
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.spaces import switch
from hybrid_rag.spaces.router import NoEmbedderError, SpaceEmbedder, SpaceRouter, spec_of
from hybrid_rag.storage.base import SpaceError, SpacesChangedError
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

OLD = HashingEmbedder(DIMS, model="fake-hashing")
NEW = HashingEmbedder(48, model="fake-hashing-v2")
CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
SETTINGS = RetrievalSettings(dense_k=10, lexical_k=10, rerank_candidates=10, rerank_top_n=5)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def router(store: InMemoryChunkStore, *embedders: HashingEmbedder, **kw: object) -> SpaceRouter:
    return SpaceRouter(store, [SpaceEmbedder(spec_of(e), e) for e in embedders], **kw)  # type: ignore[arg-type]


async def fresh_embedders() -> tuple[HashingEmbedder, HashingEmbedder]:
    return HashingEmbedder(DIMS, model="fake-hashing"), HashingEmbedder(48, model="fake-hashing-v2")


# ------------------------------------------------------------------ router ---


async def test_an_empty_store_gets_its_first_space_from_the_first_model() -> None:
    store = InMemoryChunkStore()
    r = router(store, OLD, NEW)
    [space] = await r.spaces()
    assert space.state == "active" and space.spec == spec_of(OLD)
    active, embedder = await r.active()
    assert active == space and embedder is OLD
    assert await r.writers() == {space.space_id: OLD}


async def test_two_routers_bootstrapping_at_once_agree() -> None:
    store = InMemoryChunkStore()
    a, b = router(store, OLD), router(store, OLD)
    sa, sb = await asyncio.gather(a.spaces(), b.spaces())
    assert sa == sb and len(sa) == 1


async def test_the_view_is_cached_for_refresh_s() -> None:
    store = InMemoryChunkStore()
    clock = Clock()
    r = router(store, OLD, NEW, refresh_s=5.0, clock=clock)
    await r.spaces()
    await store.create_space(spec_of(NEW))
    assert len(await r.spaces()) == 1  # still cached
    assert len(await r.spaces(fresh=True)) == 2
    await store.create_space(SpaceSpec(model="third", dimensions=8))
    clock.t = 5.0
    assert len(await r.spaces()) == 3  # expired


async def test_missing_embedders_are_named() -> None:
    store = InMemoryChunkStore()
    await router(store, OLD).spaces()
    await store.create_space(spec_of(NEW))
    only_old = router(store, OLD)
    with pytest.raises(NoEmbedderError, match=r"fake-hashing-v2 \(48 dims\), building"):
        await only_old.writers()
    only_new = router(store, NEW)
    with pytest.raises(NoEmbedderError, match="the active space 1 uses fake-hashing"):
        await only_new.active()
    # Prefixes are part of a space's identity: same model, other prefixes, other space.
    prefixed = SpaceRouter(store, [SpaceEmbedder(spec_of(OLD, "doc: ", "query: "), OLD)])
    with pytest.raises(NoEmbedderError):
        await prefixed.active()


async def test_queries_fall_back_to_bm25_without_an_embedder_for_the_active_space() -> None:
    store = InMemoryChunkStore()
    await IngestionPipeline(store, OLD, CHUNKING).ingest(CORPUS)
    result = await HybridRetriever(store, NEW, OverlapReranker(), SETTINGS).retrieve(
        RetrievalQuery(text="When are refunds issued?")
    )
    assert result.degraded == ("dense",) and result.candidates


# ------------------------------------------------------------------ the switch ---


async def test_a_full_switch_while_serving() -> None:
    old, new = await fresh_embedders()
    store = InMemoryChunkStore()
    clock = Clock()
    both = router(store, old, new, refresh_s=5.0, clock=clock)
    pipeline = IngestionPipeline(store, both, CHUNKING)
    retriever = HybridRetriever(store, both, OverlapReranker(), SETTINGS)
    await pipeline.ingest(CORPUS[:2])
    query = RetrievalQuery(text="When are refunds issued to the payment method?")
    before = await retriever.retrieve(query)
    assert {u.model for u in await _usage(retriever, query)} >= {"fake-hashing"}

    # 1. create: from now on writes carry vectors for both spaces
    target = await switch.create(store, spec_of(new))
    assert target.state == "building"
    await pipeline.ingest(CORPUS[2:])
    status = await store.space_status(target.space_id)
    assert status.missing > 0  # only the documents written before it

    # Not complete yet: refused, and queries are untouched
    with pytest.raises(SpaceError, match="lacks vectors"):
        await switch.activate(both, store, target.space_id, sample=10, k=5, min_rate=0.9)
    assert (await both.active())[0].model == "fake-hashing"

    # 2. backfill
    batches: list[int] = []
    report = await switch.backfill(
        store, target, new, batch_size=2, on_batch=lambda r: batches.append(r.batches)
    )
    assert report.added == status.missing == report.embedded
    assert batches == list(range(1, report.batches + 1)) and report.index_ready
    assert report.tokens > 0 and {u.model for u in report.usage} == {"fake-hashing-v2"}
    again = await switch.backfill(store, target, new)  # resumable: nothing left
    assert again.added == 0 and again.batches == 0

    # 3. activate: smoke test on the new space, with the old one as the baseline
    activation = await switch.activate(both, store, target.space_id, sample=10, k=5, min_rate=0.9)
    assert activation.space.state == "active"
    assert activation.smoke.rate >= 0.9 and activation.baseline is not None
    assert activation.baseline.space_id == 1
    # Replicas notice within refresh_s; until then they keep serving the old space.
    assert "fake-hashing-v2" not in {u.model for u in await _usage(retriever, query)}
    clock.t += 5.0
    after = await retriever.retrieve(query)
    assert {u.model for u in await _usage(retriever, query)} >= {"fake-hashing-v2"}
    assert "fake-hashing" not in {u.model for u in await _usage(retriever, query)}
    assert after.candidates[0].chunk.key == before.candidates[0].chunk.key

    # The standby space keeps receiving writes...
    await pipeline.ingest(
        [DocumentIn(doc_id="late", title="Late", text="Written after the switch.")]
    )
    assert (await store.space_status(1)).missing == 0
    # ...so rolling back is instant and complete.
    rollback = await switch.activate(both, store, 1, sample=10, k=5, min_rate=0.9)
    assert rollback.space.state == "active"
    with pytest.raises(SpaceError, match="active"):
        await switch.drop(store, 1)
    await switch.activate(both, store, target.space_id, sample=10, k=5, min_rate=0.9)

    # 4. drop the old space: writes and queries need only the new model now
    await switch.drop(store, 1)
    only_new = router(store, new)
    await IngestionPipeline(store, only_new, CHUNKING).ingest(
        [DocumentIn(doc_id="later", title="Later", text="Only the new model is needed.")]
    )
    assert (await store.space_status(target.space_id)).missing == 0


async def _usage(retriever: HybridRetriever, query: RetrievalQuery) -> list[TokenUsage]:
    trace = TraceRecorder()
    await retriever.retrieve(query, trace)
    return list(trace.usage)


class Garbage(HashingEmbedder):
    """Right size, wrong vectors: what a misconfigured model or prefix looks like."""

    async def embed_query(self, text: str) -> Embeddings:
        return await super().embed_query(text[::-1] + " unrelated noise words")


async def test_the_smoke_test_blocks_a_broken_model_unless_forced() -> None:
    old = HashingEmbedder(DIMS, model="fake-hashing")
    bad = Garbage(48, model="fake-hashing-v2")
    store = InMemoryChunkStore()
    both = router(store, old, bad)
    corpus = [
        DocumentIn(doc_id=f"d{i}", title=f"Doc {i}", text=f"Topic {w} explained in detail.")
        for i, w in enumerate(
            [
                "refunds",
                "invoices",
                "laptops",
                "passwords",
                "holidays",
                "printers",
                "payroll",
                "badges",
                "parking",
                "travel",
                "expenses",
                "security",
                "onboarding",
                "vpn",
                "email",
                "calendar",
            ]
        )
    ]
    await IngestionPipeline(store, both, CHUNKING).ingest(corpus)
    target = await switch.create(store, spec_of(bad))
    await switch.backfill(store, target, bad)
    with pytest.raises(SpaceError, match="smoke test"):
        await switch.activate(both, store, target.space_id, sample=16, k=3, min_rate=0.9)
    assert (await both.active())[0].space_id == 1
    forced = await switch.activate(
        both, store, target.space_id, sample=16, k=3, min_rate=0.9, force=True
    )
    assert forced.space.state == "active" and forced.smoke.rate < 0.9
    assert forced.baseline is not None and forced.baseline.rate == 1.0


async def test_activation_needs_an_embedder_for_the_target() -> None:
    store = InMemoryChunkStore()
    await IngestionPipeline(store, OLD, CHUNKING).ingest(CORPUS[:1])
    target = await store.create_space(spec_of(NEW))
    with pytest.raises(NoEmbedderError):
        await switch.activate(router(store, OLD), store, target.space_id, sample=5, k=5, min_rate=0)
    with pytest.raises(SpaceError, match="no embedding space 9"):
        await switch.space(store, 9)


class CreatesSpaceOnFirstWrite(InMemoryChunkStore):
    """A space appears between the pipeline reading the spaces and writing."""

    def __init__(self, spec: SpaceSpec) -> None:
        super().__init__()
        self.spec: SpaceSpec | None = spec
        self.rejected = 0

    async def upsert_document(self, document, chunks, vectors):  # type: ignore[no-untyped-def]
        if self.spec is not None:
            await self.create_space(self.spec)
            self.spec = None
        try:
            await super().upsert_document(document, chunks, vectors)
        except SpacesChangedError:
            self.rejected += 1
            raise


async def test_a_write_racing_a_new_space_is_retried_with_both_vectors() -> None:
    old, new = await fresh_embedders()
    store = CreatesSpaceOnFirstWrite(spec_of(new))
    both = router(store, old, new, refresh_s=60.0)  # a stale cache, on purpose
    await both.spaces()
    await IngestionPipeline(store, both, CHUNKING).ingest(CORPUS[:1])
    assert store.rejected == 1
    assert (await store.space_status(2)).missing == 0
    assert old.calls == 1 and new.calls == 1  # the old space's vectors were not recomputed


async def test_writes_racing_a_backfill_and_an_activation_leave_no_gaps() -> None:
    old, new = await fresh_embedders()
    store = InMemoryChunkStore()
    both = router(store, old, new)
    pipeline = IngestionPipeline(store, both, CHUNKING)
    await pipeline.ingest(CORPUS)
    target = await switch.create(store, spec_of(new))

    async def writes() -> None:
        for i in range(20):
            doc = DocumentIn(doc_id=f"w{i}", title="W", text=f"Concurrent write number {i}.")
            await pipeline.ingest([doc])
            await asyncio.sleep(0)

    async def switch_over() -> None:
        await switch.backfill(store, target, new, batch_size=1)
        await switch.activate(both, store, target.space_id, sample=5, k=10, min_rate=0.0)

    await asyncio.gather(writes(), switch_over())
    for space in await store.list_spaces():
        assert (await store.space_status(space.space_id)).missing == 0


# ------------------------------------------------------------------ API ---


def _settings(**extra: object) -> Settings:
    return Settings.model_validate(
        {
            "embedding": {"kind": "fake", "model": "fake-hashing", "dimensions": DIMS},
            "chunking": CHUNKING.model_dump(),
            "reranker": {"kind": "fake"},
            "llm": {"kind": "fake"},
            "spaces": {"refresh_s": 0},
            **extra,
        }
    )


async def test_readyz_reports_the_space_and_fails_without_its_embedder() -> None:
    store = InMemoryChunkStore()
    await IngestionPipeline(store, OLD, CHUNKING).ingest(CORPUS[:1])

    def app_for(embedder: HashingEmbedder) -> httpx.AsyncClient:
        c = Container.assemble(
            _settings(),
            store=store,
            embedder=embedder,
            reranker=OverlapReranker(),
            llm=_llm(),
            pricing=PriceTable.load(PRICING_FILE),
        )
        transport = httpx.ASGITransport(app=create_app(container=c))
        return httpx.AsyncClient(transport=transport, base_url="http://t")

    async with app_for(OLD) as ok:
        r = await ok.get("/readyz")
    assert r.status_code == 200
    assert r.json()["embedding_space"] == {
        "space_id": 1,
        "model": "fake-hashing",
        "dimensions": DIMS,
    }
    async with app_for(NEW) as wrong:
        r = await wrong.get("/readyz")
    assert r.status_code == 503 and r.json()["error"] == "no_embedder_for_active_space"


async def test_the_container_wires_both_models_from_settings() -> None:
    settings = _settings(
        embedding_next={
            "kind": "fake",
            "model": "fake-hashing-v2",
            "dimensions": 48,
            "query_prefix": "q: ",
        }
    )
    c = await Container.build(settings)
    try:
        specs = [e.spec for e in c.spaces.embedders]
        assert specs == [
            SpaceSpec(model="fake-hashing", dimensions=DIMS),
            SpaceSpec(model="fake-hashing-v2", dimensions=48, query_prefix="q: "),
        ]
        assert c.next_embedder is not None and c.next_embedder.dimensions == 48
    finally:
        await c.aclose()


def _llm() -> LLMProvider:
    return ExtractiveLLM()
