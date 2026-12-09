"""Behavioural contract every :class:`ChunkStore` backend must satisfy.

Subclass ``StoreContract`` and provide an async ``store`` fixture yielding an *empty* store:
no documents, and either no embedding space or only the active one for ``SPEC`` (what
``db migrate`` creates).
"""

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from hybrid_rag.domain.models import Chunk, Document, EmbeddingSpace, Metadata, SpaceSpec
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.base import (
    MAX_DIMS,
    ChunkStore,
    SpaceError,
    SpacesChangedError,
    StoreError,
)
from tests.conftest import DIMS

NOW = datetime(2026, 1, 1, tzinfo=UTC)
EMB = HashingEmbedder(dimensions=DIMS)
SPEC = SpaceSpec(model=EMB.model, dimensions=DIMS)
EMB2 = HashingEmbedder(dimensions=48, model="fake-hashing-v2")
SPEC2 = SpaceSpec(model=EMB2.model, dimensions=48, query_prefix="q: ")


def doc(doc_id: str, *, tenant: str = "default", **meta: str) -> Document:
    return Document(
        doc_id=doc_id,
        title=doc_id.title(),
        source_uri=None,
        mime_type="text/plain",
        content_sha256="0" * 64,
        ingest_fingerprint=f"fp-{doc_id}",
        metadata=dict(meta),
        created_at=NOW,
        updated_at=NOW,
        tenant=tenant,
    )


def chunks(doc_id: str, texts: list[str], *, tenant: str = "default", **meta: str) -> list[Chunk]:
    out, pos = [], 0
    for i, t in enumerate(texts):
        out.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"c{i:04d}",
                ordinal=i,
                doc_title=doc_id.title(),
                text=t,
                char_start=pos,
                char_end=pos + len(t),
                token_count=max(1, len(t.split())),
                section_path=("Top", "Sub"),
                metadata=dict(meta),
                tenant=tenant,
            )
        )
        pos += len(t) + 2
    return out


async def first_space(store: ChunkStore) -> EmbeddingSpace:
    spaces = await store.list_spaces()
    if not spaces:
        return await store.create_space(SPEC, active=True)
    return next(s for s in spaces if s.spec == SPEC)


def embedder_for(space: EmbeddingSpace) -> HashingEmbedder:
    return EMB if space.dimensions == DIMS else EMB2


async def vectors_for(store: ChunkStore, texts: Sequence[str]) -> dict[int, list[list[float]]]:
    """A vector per text for every live space, as an ingest would write them."""
    spaces = await store.list_spaces() or [await first_space(store)]
    return {
        s.space_id: (await embedder_for(s).embed_documents(list(texts))).vectors for s in spaces
    }


async def put(
    store: ChunkStore, doc_id: str, texts: list[str], *, tenant: str = "default", **meta: str
) -> list[Chunk]:
    cs = chunks(doc_id, texts, tenant=tenant, **meta)
    vectors = await vectors_for(store, texts)
    await store.upsert_document(doc(doc_id, tenant=tenant, **meta), cs, vectors)
    return cs


async def search(
    store: ChunkStore,
    text: str,
    k: int,
    filters: Metadata | None = None,
    *,
    space: int = 0,
    tenant: str = "default",
) -> list[str]:
    target = (
        await first_space(store)
        if space == 0
        else next(s for s in await store.list_spaces() if s.space_id == space)
    )
    q = (await embedder_for(target).embed_query(text)).vectors[0]
    hits = await store.dense_search(q, k, filters, space_id=target.space_id, tenant=tenant)
    return [h.chunk.key for h in hits]


class StoreContract:
    async def test_roundtrip_document_and_chunks(self, store: ChunkStore) -> None:
        cs = await put(store, "billing", ["refunds take five days", "invoices monthly"], team="fin")
        got = await store.get_document("billing", tenant="default")
        assert got == doc("billing", team="fin")
        assert await store.count_chunks() == 2
        assert await store.count_chunks("billing", tenant="default") == 2
        assert await store.get_chunks([c.key for c in cs] + ["nope:c0000"], tenant="default") == {
            c.key: c for c in cs
        }
        assert await store.get_document("missing", tenant="default") is None

    async def test_upsert_replaces_all_chunks(self, store: ChunkStore) -> None:
        await put(store, "d", ["alpha one", "beta two", "gamma three"])
        await put(store, "d", ["delta four"])
        assert await store.count_chunks("d", tenant="default") == 1
        assert await store.lexical_search("gamma", 10, tenant="default") == []
        hits = await store.lexical_search("delta", 10, tenant="default")
        assert [h.chunk.key for h in hits] == ["d:c0000"]
        assert await search(store, "gamma three", 10) == ["d:c0000"]

    async def test_delete_cascades(self, store: ChunkStore) -> None:
        await put(store, "d", ["alpha one"])
        assert await store.delete_document("d", tenant="default") is True
        assert await store.delete_document("d", tenant="default") is False
        assert await store.count_chunks() == 0
        assert await store.lexical_search("alpha", 10, tenant="default") == []
        assert await search(store, "alpha", 10) == []

    async def test_dense_search_ranks_by_cosine(self, store: ChunkStore) -> None:
        await put(store, "d", ["refund policy for customers", "laptop setup guide", "refund"])
        space = await first_space(store)
        q = (await EMB.embed_query("refund policy for customers")).vectors[0]
        hits = await store.dense_search(q, 3, space_id=space.space_id, tenant="default")
        assert hits[0].chunk.key == "d:c0000"
        assert hits[0].score == pytest.approx(1.0, abs=1e-4)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
        assert len(await search(store, "x", 2)) == 2
        assert await search(store, "x", 0) == []

    async def test_lexical_search_bm25(self, store: ChunkStore) -> None:
        await put(
            store,
            "d",
            ["error E-4012 means expired key", "rotate keys in settings", "unrelated laptop text"],
        )
        hits = await store.lexical_search("what does E-4012 mean", 10, tenant="default")
        assert hits[0].chunk.key == "d:c0000"
        assert all(h.chunk.key != "d:c0002" for h in hits)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    @pytest.mark.parametrize(
        "query", ['key: "rotate" (+settings) -AND OR*', "settings:rotate", "???", "  "]
    )
    async def test_lexical_search_treats_query_syntax_as_text(
        self, store: ChunkStore, query: str
    ) -> None:
        await put(store, "d", ["rotate keys in settings"])
        hits = await store.lexical_search(query, 10, tenant="default")  # must not raise
        assert all(h.chunk.key == "d:c0000" for h in hits)

    async def test_filters_apply_to_both_retrievers(self, store: ChunkStore) -> None:
        await put(store, "fin", ["refund within thirty days"], team="finance")
        await put(store, "ppl", ["refund of laptop deposit"], team="people")
        f: Metadata = {"team": "people"}
        assert [
            h.chunk.doc_id for h in await store.lexical_search("refund", 10, f, tenant="default")
        ] == ["ppl"]
        assert await search(store, "refund", 10, f) == ["ppl:c0000"]
        assert await store.lexical_search("refund", 10, {"team": "nobody"}, tenant="default") == []

    async def test_rejects_bad_embeddings(self, store: ChunkStore) -> None:
        sid = (await first_space(store)).space_id
        cs = chunks("d", ["x y"])
        with pytest.raises(StoreError):
            await store.upsert_document(doc("d"), cs, {sid: [[0.1] * (DIMS + 1)]})
        with pytest.raises(StoreError):
            await store.upsert_document(doc("d"), cs, {sid: []})
        with pytest.raises(StoreError):
            await store.upsert_document(doc("other"), cs, {sid: [[0.1] * DIMS]})
        with pytest.raises(StoreError):
            await store.dense_search([0.1] * (DIMS - 1), 5, space_id=sid, tenant="default")
        with pytest.raises(SpaceError):
            await store.dense_search([0.1] * DIMS, 5, space_id=sid + 99, tenant="default")
        assert await store.count_chunks() == 0  # nothing half-written

    async def test_sample_chunks_is_a_stable_spread(self, store: ChunkStore) -> None:
        await put(store, "a", ["one", "two", "three"])
        await put(store, "b", ["four", "five"])
        first = [c.key for c in await store.sample_chunks(4)]
        assert len(first) == 4 and len(set(first)) == 4
        assert [c.key for c in await store.sample_chunks(4)] == first
        assert len(await store.sample_chunks(100)) == 5

    async def test_set_fingerprint_is_compare_and_set(self, store: ChunkStore) -> None:
        await put(store, "d", ["text"])
        assert await store.set_fingerprint("d", "wrong", "new", tenant="default") is False
        assert await store.set_fingerprint("d", "fp-d", "new", tenant="default") is True
        got = await store.get_document("d", tenant="default")
        assert got is not None and got.ingest_fingerprint == "new"
        assert await store.set_fingerprint("missing", "fp", "new", tenant="default") is False

    # ------------------------------------------------------------- embedding spaces ---

    async def test_one_active_space_to_start(self, store: ChunkStore) -> None:
        space = await first_space(store)
        assert space.state == "active" and space.spec == SPEC
        assert space.activated_at is not None
        assert await store.list_spaces() == [space]
        with pytest.raises(SpaceError, match="already exists"):
            await store.create_space(SPEC)
        with pytest.raises(SpaceError):
            await store.create_space(SPEC2, active=True)  # only the very first space
        too_big = SpaceSpec(model="huge", dimensions=MAX_DIMS + 1)
        with pytest.raises(SpaceError):
            await store.create_space(too_big)

    async def test_writes_must_cover_every_live_space(self, store: ChunkStore) -> None:
        first = await first_space(store)
        new = await store.create_space(SPEC2)
        assert new.state == "building" and new.spec == SPEC2 and new.activated_at is None
        assert [s.space_id for s in await store.list_spaces()] == [first.space_id, new.space_id]
        cs = chunks("d", ["refund policy"])
        only_first = {first.space_id: (await EMB.embed_documents(["refund policy"])).vectors}
        with pytest.raises(SpacesChangedError):
            await store.upsert_document(doc("d"), cs, only_first)
        assert await store.count_chunks() == 0
        await put(store, "d", ["refund policy", "laptop setup"])
        # Each space has its own vectors and size, and can be searched on its own.
        assert (await search(store, "refund policy", 1, space=new.space_id)) == ["d:c0000"]
        assert (await search(store, "refund policy", 1)) == ["d:c0000"]
        with pytest.raises(StoreError):
            await store.dense_search([0.1] * DIMS, 5, space_id=new.space_id, tenant="default")
        status = await store.space_status(new.space_id)
        assert (status.chunks, status.missing) == (2, 0)

    async def test_backfill_fills_gaps_and_never_overwrites(self, store: ChunkStore) -> None:
        await put(store, "a", ["refund policy", "laptop setup"])
        await put(store, "b", ["holiday calendar"])
        new = await store.create_space(SPEC2)
        missing = await store.chunks_missing_vectors(new.space_id, 2)
        assert [c.key for c in missing] == ["a:c0000", "a:c0001"]  # key order, limited
        assert (await store.space_status(new.space_id)).missing == 3

        laptop = (await EMB2.embed_documents(["laptop setup"])).vectors[0]
        refund = (await EMB2.embed_documents(["refund policy"])).vectors[0]
        assert await store.put_vectors(new.space_id, {"a:c0001": laptop, "gone:c0000": laptop}) == 1
        # Already has one: a later write's vector is fresher and must not be replaced.
        assert await store.put_vectors(new.space_id, {"a:c0001": refund}) == 0
        assert await search(store, "laptop setup", 1, space=new.space_id) == ["a:c0001"]
        assert [c.key for c in await store.chunks_missing_vectors(new.space_id, 10)] == [
            "a:c0000",
            "b:c0000",
        ]
        # A document rewritten during the backfill arrives with its vectors for every space.
        await put(store, "b", ["holiday calendar 2027"])
        assert [c.key for c in await store.chunks_missing_vectors(new.space_id, 10)] == ["a:c0000"]
        await store.delete_document("a", tenant="default")
        assert await store.chunks_missing_vectors(new.space_id, 10) == []
        assert (await store.space_status(new.space_id)).missing == 0

    async def test_activation_rollback_and_drop(self, store: ChunkStore) -> None:
        first = await first_space(store)
        await put(store, "a", ["refund policy", "laptop setup"])
        new = await store.create_space(SPEC2)
        with pytest.raises(SpaceError, match="lacks vectors"):
            await store.activate_space(new.space_id)
        for c in await store.chunks_missing_vectors(new.space_id, 10):
            vec = (await EMB2.embed_documents([c.text])).vectors[0]
            await store.put_vectors(new.space_id, {c.key: vec})
        await store.build_index(new.space_id)
        await store.build_index(new.space_id)  # idempotent
        status = await store.space_status(new.space_id)
        assert status.complete and status.index_ready

        active = await store.activate_space(new.space_id)
        assert active.state == "active" and active.activated_at is not None
        states = {s.space_id: s.state for s in await store.list_spaces()}
        assert states == {first.space_id: "standby", new.space_id: "active"}
        assert (await store.activate_space(new.space_id)).state == "active"  # no-op

        # Standby keeps receiving writes, so rolling back is instant and complete.
        await put(store, "b", ["holiday calendar"])
        assert (await store.space_status(first.space_id)).missing == 0
        await store.activate_space(first.space_id)
        states = {s.space_id: s.state for s in await store.list_spaces()}
        assert states == {first.space_id: "active", new.space_id: "standby"}

        with pytest.raises(SpaceError, match="active"):
            await store.drop_space(first.space_id)
        await store.drop_space(new.space_id)
        assert [s.space_id for s in await store.list_spaces()] == [first.space_id]
        with pytest.raises(SpaceError):
            await store.dense_search([0.1] * 48, 5, space_id=new.space_id, tenant="default")
        with pytest.raises(SpaceError):
            await store.drop_space(new.space_id)
        await put(store, "c", ["only one space now"])  # writes need only the remaining space
        assert await search(store, "laptop setup", 1) == ["a:c0001"]

    # ------------------------------------------------------------------ tenants ---

    async def test_tenants_share_document_ids_but_nothing_else(self, store: ChunkStore) -> None:
        mine = await put(store, "pricing", ["refunds take five days"], tenant="acme")
        theirs = await put(store, "pricing", ["refunds take ten days", "refunds refunds"])
        assert (await store.get_document("pricing", tenant="acme")) == doc("pricing", tenant="acme")
        assert (await store.get_document("pricing", tenant="default")) == doc("pricing")
        assert await store.get_document("pricing", tenant="globex") is None
        assert await store.count_chunks() == 3
        assert await store.count_chunks(tenant="acme") == 1
        assert await store.count_chunks("pricing", tenant="default") == 2
        with pytest.raises(StoreError):
            await store.count_chunks("pricing")  # whose?
        keys = ["pricing:c0000", "pricing:c0001"]
        assert await store.get_chunks(keys, tenant="acme") == {"pricing:c0000": mine[0]}
        assert await store.get_chunks(keys, tenant="default") == dict(
            zip(keys, theirs, strict=True)
        )

        # The other tenant's chunks match better, and still never come back.
        lexical = await store.lexical_search("refunds", 10, tenant="acme")
        assert [(h.chunk.key, h.chunk.tenant) for h in lexical] == [("pricing:c0000", "acme")]
        assert await search(store, "refunds refunds", 10, tenant="acme") == ["pricing:c0000"]
        assert await search(store, "refunds", 10, tenant="globex") == []
        assert await store.lexical_search("refunds", 10, tenant="globex") == []

        assert await store.set_fingerprint("pricing", "fp-pricing", "new", tenant="acme") is True
        assert (await store.get_document("pricing", tenant="default")) == doc("pricing")
        assert await store.delete_document("pricing", tenant="acme") is True
        assert await store.count_chunks() == 2
        assert await store.lexical_search("refunds", 10, tenant="acme") == []
        assert len(await store.lexical_search("refunds", 10, tenant="default")) == 2

    async def test_a_write_cannot_mix_tenants(self, store: ChunkStore) -> None:
        cs = chunks("pricing", ["refunds"], tenant="acme")
        with pytest.raises(StoreError):
            await store.upsert_document(doc("pricing"), cs, await vectors_for(store, ["refunds"]))
        assert await store.count_chunks() == 0

    async def test_backfill_and_sampling_span_tenants(self, store: ChunkStore) -> None:
        await put(store, "a", ["refund policy"], tenant="acme")
        await put(store, "a", ["laptop setup"])
        sampled = await store.sample_chunks(10)
        assert sorted((c.tenant, c.key) for c in sampled) == [
            ("acme", "a:c0000"),
            ("default", "a:c0000"),
        ]
        new = await store.create_space(SPEC2)
        missing = await store.chunks_missing_vectors(new.space_id, 10)
        assert sorted(c.storage_key for c in missing) == ["a:c0000", "acme/a:c0000"]
        vecs = (await EMB2.embed_documents([c.contextual_text() for c in missing])).vectors
        added = await store.put_vectors(
            new.space_id, {c.storage_key: v for c, v in zip(missing, vecs, strict=True)}
        )
        assert added == 2
        assert await store.chunks_missing_vectors(new.space_id, 10) == []
        assert await search(store, "refund policy", 5, space=new.space_id, tenant="acme") == [
            "a:c0000"
        ]
