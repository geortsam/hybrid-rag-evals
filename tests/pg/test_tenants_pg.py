"""Tenants in Postgres: the upgrade from before tenants, the integrity checks, and the plans."""

from pathlib import Path

import psycopg
import pytest
from pgvector.psycopg import register_vector_async
from psycopg.types.json import Jsonb

from hybrid_rag.auth.keys import generate_key
from hybrid_rag.auth.store import PostgresKeyStore
from hybrid_rag.domain.models import ChunkingConfig, DocumentIn
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.jobs.queue import PostgresJobQueue
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.migrations import migrate
from hybrid_rag.storage.postgres import PostgresChunkStore, lexical_sql
from tests.conftest import CORPUS, DIMS
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS
from tests.pg.legacy import migrations_up_to, reset_schema

pytestmark = pytest.mark.pg

CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")


async def test_data_from_before_tenants_belongs_to_the_default_tenant(
    pg_url: str, tmp_path: Path
) -> None:
    await reset_schema(pg_url)
    before = migrations_up_to(tmp_path, "0005")
    await migrate(pg_url, before, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    async with await psycopg.AsyncConnection.connect(pg_url) as conn:
        key = generate_key("old", ("query",)).record
        await conn.execute(
            "INSERT INTO api_keys (key_id, name, prefix, key_sha256, scopes) "
            "VALUES (%s, %s, %s, %s, %s)",
            (key.key_id, key.name, key.prefix, key.key_sha256, list(key.scopes)),
        )
        await conn.execute(
            "INSERT INTO ingest_jobs (job_id, payload, max_attempts) VALUES ('old', %s, 3)",
            (Jsonb({"documents": [CORPUS[0].model_dump(mode="json")], "chunking": None}),),
        )
        await conn.commit()
    # Documents from before tenants: see test_trust_migration, which reads them back.

    applied = await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    assert applied[0] == "0006_tenants"
    keys = await PostgresKeyStore.connect(pg_url, max_size=1)
    queue = await PostgresJobQueue.connect(pg_url, max_size=1)
    try:
        found = await keys.get_by_prefix(key.prefix)
        assert found is not None and found.tenant == "default"
        job = await queue.get("old", tenant="default")
        assert job is not None and (job.tenant, job.priority, job.processed) == ("default", 0, 0)
    finally:
        await keys.close()
        await queue.close()


async def test_keys_keep_their_tenant(migrated_url: str) -> None:
    store = await PostgresKeyStore.connect(migrated_url, max_size=1)
    try:
        new = generate_key("acme-ci", ("ingest",), tenant="acme")
        await store.create(new.record)
        found = await store.get_by_prefix(new.record.prefix)
        assert found is not None and found.tenant == "acme"
    finally:
        await store.close()


async def test_storage_ids_must_match_the_tenant(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    await IngestionPipeline(pg_store, HashingEmbedder(DIMS), CHUNKING).ingest(
        [DocumentIn(doc_id="pricing", title="Pricing", text="Plans cost money.")], tenant="acme"
    )
    async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
        cur = await conn.execute("SELECT doc_id, tenant FROM documents")
        assert await cur.fetchall() == [("acme/pricing", "acme")]
        cur = await conn.execute("SELECT chunk_key, tenant FROM chunks")
        assert await cur.fetchall() == [("acme/pricing:c0000", "acme")]
        for bad in (
            "UPDATE documents SET tenant = 'globex'",
            "UPDATE chunks SET tenant = 'default'",
        ):
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(bad)
            await conn.rollback()


async def test_searches_keep_their_plans_with_the_tenant_filter(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    """The tenant is a filter on every search, and BM25 must still stop after the top rows.
    (Dense search: see test_dense_queries_use_the_space_index, which needs more rows.)"""
    await IngestionPipeline(pg_store, HashingEmbedder(DIMS), CHUNKING).ingest(CORPUS)
    async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
        await register_vector_async(conn)
        cur = await conn.execute(
            "EXPLAIN " + lexical_sql(filtered=False),
            {"q": "What is the policy for refunds", "n": 10, "t": "default"},
        )
        assert "TopK" in "\n".join(r[0] for r in await cur.fetchall())
