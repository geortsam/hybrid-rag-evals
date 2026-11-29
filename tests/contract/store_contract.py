"""Behavioural contract every :class:`ChunkStore` backend must satisfy.

Subclass ``StoreContract`` and provide an async ``store`` fixture yielding an *empty* store
with dimension ``tests.conftest.DIMS``.
"""

from datetime import UTC, datetime

import pytest

from hybrid_rag.domain.models import Chunk, Document, Metadata
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.base import ChunkStore, StoreError
from tests.conftest import DIMS

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def doc(doc_id: str, **meta: str) -> Document:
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
    )


def chunks(doc_id: str, texts: list[str], **meta: str) -> list[Chunk]:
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
            )
        )
        pos += len(t) + 2
    return out


EMB = HashingEmbedder(dimensions=DIMS)


async def put(store: ChunkStore, doc_id: str, texts: list[str], **meta: str) -> list[Chunk]:
    cs = chunks(doc_id, texts, **meta)
    vecs = (await EMB.embed_documents([c.text for c in cs])).vectors
    await store.upsert_document(doc(doc_id, **meta), cs, vecs)
    return cs


async def qvec(text: str) -> list[float]:
    return (await EMB.embed_query(text)).vectors[0]


class StoreContract:
    async def test_roundtrip_document_and_chunks(self, store: ChunkStore) -> None:
        cs = await put(store, "billing", ["refunds take five days", "invoices monthly"], team="fin")
        got = await store.get_document("billing")
        assert got == doc("billing", team="fin")
        assert await store.count_chunks() == 2
        assert await store.count_chunks("billing") == 2
        assert await store.get_chunks([c.key for c in cs] + ["nope:c0000"]) == {
            c.key: c for c in cs
        }
        assert await store.get_document("missing") is None

    async def test_upsert_replaces_all_chunks(self, store: ChunkStore) -> None:
        await put(store, "d", ["alpha one", "beta two", "gamma three"])
        await put(store, "d", ["delta four"])
        assert await store.count_chunks("d") == 1
        assert await store.lexical_search("gamma", 10) == []
        hits = await store.lexical_search("delta", 10)
        assert [h.chunk.key for h in hits] == ["d:c0000"]

    async def test_delete_cascades(self, store: ChunkStore) -> None:
        await put(store, "d", ["alpha one"])
        assert await store.delete_document("d") is True
        assert await store.delete_document("d") is False
        assert await store.count_chunks() == 0
        assert await store.lexical_search("alpha", 10) == []
        assert await store.dense_search(await qvec("alpha"), 10) == []

    async def test_dense_search_ranks_by_cosine(self, store: ChunkStore) -> None:
        await put(store, "d", ["refund policy for customers", "laptop setup guide", "refund"])
        hits = await store.dense_search(await qvec("refund policy for customers"), 3)
        assert hits[0].chunk.key == "d:c0000"
        assert hits[0].score == pytest.approx(1.0, abs=1e-4)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
        assert len(await store.dense_search(await qvec("x"), 2)) == 2
        assert await store.dense_search(await qvec("x"), 0) == []

    async def test_lexical_search_bm25(self, store: ChunkStore) -> None:
        await put(
            store,
            "d",
            ["error E-4012 means expired key", "rotate keys in settings", "unrelated laptop text"],
        )
        hits = await store.lexical_search("what does E-4012 mean", 10)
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
        hits = await store.lexical_search(query, 10)  # must not raise
        assert all(h.chunk.key == "d:c0000" for h in hits)

    async def test_filters_apply_to_both_retrievers(self, store: ChunkStore) -> None:
        await put(store, "fin", ["refund within thirty days"], team="finance")
        await put(store, "ppl", ["refund of laptop deposit"], team="people")
        f: Metadata = {"team": "people"}
        assert [h.chunk.doc_id for h in await store.lexical_search("refund", 10, f)] == ["ppl"]
        assert [h.chunk.doc_id for h in await store.dense_search(await qvec("refund"), 10, f)] == [
            "ppl"
        ]
        assert await store.lexical_search("refund", 10, {"team": "nobody"}) == []

    async def test_rejects_bad_embeddings(self, store: ChunkStore) -> None:
        cs = chunks("d", ["x y"])
        with pytest.raises(StoreError):
            await store.upsert_document(doc("d"), cs, [[0.1] * (DIMS + 1)])
        with pytest.raises(StoreError):
            await store.upsert_document(doc("d"), cs, [])
        with pytest.raises(StoreError):
            await store.upsert_document(doc("other"), cs, [[0.1] * DIMS])
        with pytest.raises(StoreError):
            await store.dense_search([0.1] * (DIMS - 1), 5)
