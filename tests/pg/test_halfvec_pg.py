"""Embedding models above 2,000 dimensions: HNSW indexes on halfvec, exact scores."""

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector_async

from hybrid_rag.domain.models import ChunkingConfig
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.spaces import switch
from hybrid_rag.spaces.router import spec_of
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.storage.migrations import MigrationError, migrate
from hybrid_rag.storage.postgres import PostgresChunkStore, dense_sql, index_name
from tests.conftest import CORPUS, DIMS
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS
from tests.pg.legacy import reset_schema

pytestmark = pytest.mark.pg

CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
LARGE = 3072  # text-embedding-3-large
QUESTIONS = ["When are refunds issued?", "What does error E-4012 mean?", "How do I rotate keys?"]


async def index_definition(url: str, space_id: int) -> str:
    async with await psycopg.AsyncConnection.connect(url) as conn:
        cur = await conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = %s", (index_name(space_id),)
        )
        row = await cur.fetchone()
    assert row is not None
    return str(row[0])


async def test_a_new_database_takes_a_large_model(pg_url: str) -> None:
    await reset_schema(pg_url)
    await migrate(pg_url, MIGRATIONS, embedding_model="fake-large", embedding_dim=LARGE)
    assert "halfvec(3072)" in await index_definition(pg_url, 1)

    embedder = HashingEmbedder(LARGE, model="fake-large")
    store = await PostgresChunkStore.connect(pg_url, max_size=2)
    oracle = InMemoryChunkStore()
    try:
        for target in (store, oracle):
            await IngestionPipeline(target, embedder, CHUNKING).ingest(CORPUS)
        for question in QUESTIONS:
            q = (await embedder.embed_query(question)).vectors[0]
            pg = await store.dense_search(q, 5, space_id=1, tenant="default")
            exact = await oracle.dense_search(q, 5, space_id=1, tenant="default")
            assert [h.chunk.key for h in pg] == [h.chunk.key for h in exact]
            # Found through the half-precision index, scored in full precision.
            assert [h.score for h in pg] == pytest.approx([h.score for h in exact], abs=1e-6)
    finally:
        await store.close()


async def test_beyond_the_halfvec_limit_is_refused(pg_url: str) -> None:
    await reset_schema(pg_url)
    with pytest.raises(MigrationError, match="4000"):
        await migrate(pg_url, MIGRATIONS, embedding_model="too-big", embedding_dim=4001)


async def test_switching_to_a_large_model(pg_store: PostgresChunkStore, migrated_url: str) -> None:
    await IngestionPipeline(pg_store, HashingEmbedder(DIMS, model=EMBED_MODEL), CHUNKING).ingest(
        CORPUS
    )
    large = HashingEmbedder(LARGE, model="fake-large")
    space = await switch.create(pg_store, spec_of(large))
    await switch.backfill(pg_store, space, large)
    assert "halfvec_cosine_ops" in await index_definition(migrated_url, space.space_id)
    active = await pg_store.activate_space(space.space_id)
    assert active.state == "active"
    smoke = await switch.smoke_test(pg_store, active, large, sample=8, k=3)
    assert smoke.found == smoke.sampled


async def test_large_spaces_are_searched_through_their_index(
    pg_url: str,
) -> None:
    """Enough rows that the planner picks the halfvec HNSW index on its own."""
    dims = 2048
    await reset_schema(pg_url)
    await migrate(pg_url, MIGRATIONS, embedding_model="fake-2048", embedding_dim=dims)
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await register_vector_async(conn)
        await conn.execute(
            "INSERT INTO documents (doc_id, title, mime_type, content_sha256, "
            "ingest_fingerprint, created_at, updated_at, tenant) "
            "VALUES ('d', 'D', 'text/plain', repeat('0', 64), 'fp', now(), now(), 'default')"
        )
        await conn.execute(
            "INSERT INTO chunks (chunk_key, doc_id, chunk_id, ordinal, doc_title, text, "
            "char_start, char_end, token_count, tenant) "
            "SELECT 'd:c' || lpad(i::text, 4, '0'), 'd', 'c' || lpad(i::text, 4, '0'), i, 'D', "
            "'text ' || i, i * 10, i * 10 + 5, 1, 'default' FROM generate_series(0, 2999) i"
        )
        await conn.execute(
            "INSERT INTO chunk_embeddings (space_id, chunk_key, embedding) "
            "SELECT 1, chunk_key, (SELECT array_agg(random()) FROM generate_series(1, %s) "
            "WHERE chunk_key IS NOT NULL)::vector FROM chunks",
            (dims,),
        )
        await conn.execute("ANALYZE chunks")
        await conn.execute("ANALYZE chunk_embeddings")
        q = np.random.default_rng(1).random(dims, dtype=np.float32)
        cur = await conn.execute(
            "EXPLAIN " + dense_sql(1, dims, filtered=False), {"q": q, "k": 20, "t": "default"}
        )
        plan = "\n".join(r[0] for r in await cur.fetchall())
        assert f"Index Scan using {index_name(1)}" in plan, plan
    store = await PostgresChunkStore.connect(pg_url, max_size=1)
    try:
        hits = await store.dense_search(q.tolist(), 20, space_id=1, tenant="default")
        assert len(hits) == 20
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    finally:
        await store.close()
