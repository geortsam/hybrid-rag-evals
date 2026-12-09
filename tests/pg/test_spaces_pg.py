"""Embedding spaces on real Postgres: the 0005 upgrade, the partial indexes, a switch under
concurrent writes, and the `hybrid-rag embeddings` commands."""

import asyncio
import json
from pathlib import Path

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector_async
from psycopg.types.json import Jsonb
from typer.testing import CliRunner

from hybrid_rag._async import run
from hybrid_rag.cli import app
from hybrid_rag.domain.models import ChunkingConfig, DocumentIn, SpaceSpec
from hybrid_rag.ingestion.pipeline import IngestionPipeline, fingerprint
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.spaces import switch
from hybrid_rag.spaces.router import SpaceEmbedder, SpaceRouter, spec_of
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.storage.migrations import MigrationError, migrate
from hybrid_rag.storage.postgres import PostgresChunkStore, dense_sql, index_name, lexical_sql
from hybrid_rag.text import normalize_text, sha256_hex
from tests.conftest import CORPUS, DIMS
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS
from tests.pg.legacy import migrations_up_to, reset_schema, write_legacy_documents

pytestmark = pytest.mark.pg

CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
OLD = HashingEmbedder(DIMS, model=EMBED_MODEL)
NEW_SPEC = SpaceSpec(model="fake-hashing-v2", dimensions=48)
QUERIES = ["What does error E-4012 mean?", "refund within 30 days", "hardware security keys"]


def both(store: PostgresChunkStore) -> tuple[SpaceRouter, HashingEmbedder, HashingEmbedder]:
    old, new = HashingEmbedder(DIMS, model=EMBED_MODEL), HashingEmbedder(48, NEW_SPEC.model)
    router = SpaceRouter(store, [SpaceEmbedder(spec_of(old), old), SpaceEmbedder(NEW_SPEC, new)])
    return router, old, new


async def test_upgrading_a_single_space_database(pg_url: str, tmp_path: Path) -> None:
    """0005 moves vectors out of chunks without re-embedding, and searches stay the same."""
    await reset_schema(pg_url)
    before = migrations_up_to(tmp_path, "0004")
    await migrate(pg_url, before, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    await write_legacy_documents(pg_url, list(CORPUS), OLD, CHUNKING)

    applied = await migrate(
        pg_url,
        MIGRATIONS,
        embedding_model=EMBED_MODEL,
        embedding_dim=DIMS,
        document_prefix="search_document: ",
        query_prefix="search_query: ",
    )
    assert applied[0] == "0005_embedding_spaces"  # later migrations follow
    async with await psycopg.AsyncConnection.connect(pg_url) as conn:
        cur = await conn.execute(
            "SELECT (SELECT count(*) FROM chunks), (SELECT count(*) FROM chunk_embeddings), "
            "(SELECT count(*) FROM information_schema.columns "
            " WHERE table_name = 'chunks' AND column_name = 'embedding')"
        )
        assert await cur.fetchone() == (5, 5, 0)

    store = await PostgresChunkStore.connect(pg_url, max_size=4)
    try:
        [space] = await store.list_spaces()
        # The prefixes it was embedded with were never recorded; the settings supply them once.
        assert space.spec == SpaceSpec(
            model=EMBED_MODEL,
            dimensions=DIMS,
            document_prefix="search_document: ",
            query_prefix="search_query: ",
        )
        assert space.state == "active" and space.activated_at is not None
        status = await store.space_status(space.space_id)
        assert (status.missing, status.index_ready) == (0, True)
        with pytest.raises(MigrationError):  # different prefixes now: a different space
            await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)

        # Same rankings as an in-memory store written today.
        mem = InMemoryChunkStore()
        await IngestionPipeline(mem, OLD, CHUNKING).ingest(CORPUS)
        for q in QUERIES:
            vec = (await OLD.embed_query(q)).vectors[0]
            pg_keys = [
                h.chunk.key for h in await store.dense_search(vec, 5, space_id=1, tenant="default")
            ]
            mem_keys = [
                h.chunk.key for h in await mem.dense_search(vec, 5, space_id=1, tenant="default")
            ]
            assert pg_keys == mem_keys

        # Re-ingesting unchanged documents embeds nothing and upgrades their fingerprints.
        embedder = HashingEmbedder(DIMS, model=EMBED_MODEL)
        router = SpaceRouter(store, [SpaceEmbedder(space.spec, embedder)])
        outcomes = await IngestionPipeline(store, router, CHUNKING).ingest(CORPUS)
        assert {o.status for o in outcomes} == {"unchanged"} and embedder.calls == 0
        doc = await store.get_document("billing", tenant="default")
        assert doc is not None
        sha = sha256_hex(normalize_text(CORPUS[0].text))
        assert doc.ingest_fingerprint == fingerprint(CORPUS[0], sha, CHUNKING)
    finally:
        await store.close()


async def test_dense_queries_use_the_space_index(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    """With a few thousand chunks the planner picks the space's partial HNSW index on its
    own, for the store's exact query, with and without a metadata filter. (On a handful of
    rows a sort is cheaper, which is why this loads 3,000.)"""
    async with await psycopg.AsyncConnection.connect(migrated_url, autocommit=True) as conn:
        await register_vector_async(conn)
        await conn.execute(
            "INSERT INTO documents (doc_id, title, mime_type, content_sha256, "
            "ingest_fingerprint, created_at, updated_at, tenant) "
            "VALUES ('d', 'D', 'text/plain', repeat('0', 64), 'fp', now(), now(), 'default'), "
            "('acme/d', 'D', 'text/plain', repeat('0', 64), 'fp', now(), now(), 'acme')"
        )
        await conn.execute(  # 3,000 chunks in the default tenant, 3 in a small one
            "INSERT INTO chunks (chunk_key, doc_id, chunk_id, ordinal, doc_title, text, "
            "char_start, char_end, token_count, metadata, tenant) "
            "SELECT p || 'd:c' || lpad(i::text, 4, '0'), p || 'd', 'c' || lpad(i::text, 4, '0'), "
            "i, 'D', 'text ' || i, i * 10, i * 10 + 5, 1, '{\"trust\": \"official\"}'::jsonb, t "
            "FROM (VALUES ('', 'default', 2999), ('acme/', 'acme', 2)) v(p, t, n), "
            "generate_series(0, n) i"
        )
        await conn.execute(  # a different random vector per row (the subquery is correlated)
            "INSERT INTO chunk_embeddings (space_id, chunk_key, embedding) "
            "SELECT 1, chunk_key, (SELECT array_agg(random()) FROM generate_series(1, %s) "
            "WHERE chunk_key IS NOT NULL)::vector FROM chunks",
            (DIMS,),
        )
        await conn.execute("ANALYZE chunks")
        await conn.execute("ANALYZE chunk_embeddings")
        q = np.random.default_rng(1).random(DIMS, dtype=np.float32)
        for filters in ({}, {"trust": "official"}):
            cur = await conn.execute(
                "EXPLAIN " + dense_sql(1, DIMS, filtered=bool(filters)),
                {"q": q, "k": 50, "t": "default", "f": Jsonb(filters)},
            )
            plan = "\n".join(r[0] for r in await cur.fetchall())
            assert f"Index Scan using {index_name(1)}" in plan, plan
    hits = await pg_store.dense_search(
        q.tolist(), 50, {"trust": "official"}, space_id=1, tenant="default"
    )
    assert len(hits) == 50  # iterative scan: a filter does not starve the result
    # A small tenant among many rows still gets all of its own chunks, and only those.
    small = await pg_store.dense_search(q.tolist(), 50, space_id=1, tenant="acme")
    assert sorted(h.chunk.key for h in small) == ["d:c0000", "d:c0001", "d:c0002"]
    assert {h.chunk.tenant for h in small} == {"acme"}


async def test_settings_may_name_any_live_space(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    """After a switch, operators promote the new model to HRAG_EMBEDDING__*: migrate accepts
    it while it is live, and refuses models the database has never seen."""
    url = migrated_url
    await pg_store.create_space(NEW_SPEC)
    await migrate(url, MIGRATIONS, embedding_model=NEW_SPEC.model, embedding_dim=48)
    with pytest.raises(MigrationError, match="space 2: fake-hashing-v2 \\(48 dims\\), building"):
        await migrate(url, MIGRATIONS, embedding_model="unknown", embedding_dim=48)


async def test_a_switch_under_concurrent_writes(pg_store: PostgresChunkStore) -> None:
    router, _, new = both(pg_store)
    pipeline = IngestionPipeline(pg_store, router, CHUNKING)
    await pipeline.ingest(CORPUS)
    stale = SpaceRouter(
        pg_store, router.embedders, refresh_s=3600.0
    )  # caches "one space" until it is told otherwise by the store
    await stale.spaces()
    target = await switch.create(pg_store, NEW_SPEC)

    async def writes(pipe: IngestionPipeline, prefix: str) -> None:
        for i in range(12):
            text = f"Concurrent write {prefix} number {i}."
            await pipe.ingest([DocumentIn(doc_id=f"{prefix}{i}", title="W", text=text)])

    async def switch_over() -> None:
        await switch.backfill(pg_store, target, new, batch_size=2)
        await switch.activate(router, pg_store, target.space_id, sample=8, k=10, min_rate=0.5)

    await asyncio.gather(
        writes(pipeline, "a"),
        writes(IngestionPipeline(pg_store, stale, CHUNKING), "b"),
        switch_over(),
    )
    states = {s.space_id: s.state for s in await pg_store.list_spaces()}
    assert states == {1: "standby", target.space_id: "active"}
    for space_id in states:
        status = await pg_store.space_status(space_id)
        assert status.missing == 0 and status.chunks == 5 + 24


async def test_a_failed_index_build_is_rebuilt(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    await IngestionPipeline(pg_store, OLD, CHUNKING).ingest(CORPUS)
    router, _, new = both(pg_store)
    target = await switch.create(pg_store, NEW_SPEC)
    await switch.backfill(pg_store, target, new)
    async with await psycopg.AsyncConnection.connect(
        migrated_url,
        autocommit=True,
    ) as conn:
        # What an interrupted CREATE INDEX CONCURRENTLY leaves behind.
        await conn.execute(
            "UPDATE pg_index SET indisvalid = false "
            f"WHERE indexrelid = '{index_name(target.space_id)}'::regclass"
        )
    assert not (await pg_store.space_status(target.space_id)).index_ready
    with pytest.raises(Exception, match="no valid index"):
        await switch.activate(router, pg_store, target.space_id, sample=5, k=10, min_rate=0.5)
    await pg_store.build_index(target.space_id)
    assert (await pg_store.space_status(target.space_id)).index_ready


def test_the_embeddings_commands(migrated_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    env = {
        "HRAG_STORE__BACKEND": "postgres",
        "HRAG_DATABASE__URL": migrated_url,
        "HRAG_EMBEDDING__KIND": "fake",
        "HRAG_EMBEDDING__MODEL": EMBED_MODEL,
        "HRAG_EMBEDDING__DIMENSIONS": str(DIMS),
        "HRAG_RERANKER__KIND": "fake",
        "HRAG_LLM__KIND": "fake",
        "HRAG_CHUNKING__TOKENIZER": "regex",
        "HRAG_LOG_JSON": "false",
        "HRAG_SPACES__SMOKE_SAMPLE": "5",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    async def ingest() -> None:
        store = await PostgresChunkStore.connect(migrated_url, max_size=1)
        try:
            await IngestionPipeline(store, OLD, CHUNKING).ingest(CORPUS)
        finally:
            await store.close()

    run(ingest())
    cli = CliRunner()

    def lines(result: object) -> list[dict[str, object]]:
        out = getattr(result, "stdout", "")
        return [json.loads(line) for line in out.strip().splitlines()]

    assert cli.invoke(app, ["embeddings", "create"]).exit_code == 2  # no next model configured
    monkeypatch.setenv("HRAG_EMBEDDING_NEXT__KIND", "fake")
    monkeypatch.setenv("HRAG_EMBEDDING_NEXT__MODEL", NEW_SPEC.model)
    monkeypatch.setenv("HRAG_EMBEDDING_NEXT__DIMENSIONS", "48")

    created = cli.invoke(app, ["embeddings", "create"])
    assert created.exit_code == 0, created.output
    assert lines(created)[0]["state"] == "building" and lines(created)[0]["space_id"] == 2
    early = cli.invoke(app, ["embeddings", "activate", "2"])
    assert early.exit_code == 1 and "lacks vectors for 5 of 5 chunks" in early.output

    filled = cli.invoke(app, ["embeddings", "backfill"])
    assert filled.exit_code == 0, filled.output
    report = lines(filled)[-1]
    assert report["added"] == 5 and report["index_ready"] is True
    assert report["next"] == "hybrid-rag embeddings activate 2"

    switched = cli.invoke(app, ["embeddings", "activate", "2"])
    assert switched.exit_code == 0, switched.output
    out = lines(switched)[0]
    assert out["active"]["space_id"] == 2  # type: ignore[index]
    assert out["smoke_test"] == {"space_id": 2, "found": 5, "sampled": 5, "k": 10}
    assert out["previous_space_smoke_test"]["space_id"] == 1  # type: ignore[index]

    status = {s["space_id"]: s for s in lines(cli.invoke(app, ["embeddings", "status"]))}
    assert status[1]["state"] == "standby" and status[2]["state"] == "active"
    assert status[2]["missing"] == 0 and status[2]["embedder_configured"] is True

    assert cli.invoke(app, ["embeddings", "activate", "1"]).exit_code == 0  # rollback
    assert cli.invoke(app, ["embeddings", "drop", "1", "--yes"]).exit_code == 1  # active
    assert cli.invoke(app, ["embeddings", "activate", "2"]).exit_code == 0
    assert cli.invoke(app, ["embeddings", "drop", "1"], input="n\n").exit_code == 1  # declined
    dropped = cli.invoke(app, ["embeddings", "drop", "1", "--yes"])
    assert dropped.exit_code == 0 and lines(dropped)[0]["dropped"]["space_id"] == 1  # type: ignore[index]
    assert [s["space_id"] for s in lines(cli.invoke(app, ["embeddings", "status"]))] == [2]


async def test_bm25_queries_use_the_top_k_scan(
    pg_store: PostgresChunkStore, migrated_url: str
) -> None:
    """Ordering BM25 by score alone lets pg_search stop after the top rows. With a
    tie-breaker column in ORDER BY it fetches every match, nearly the whole table for a
    question full of common words: the bottleneck the load test found."""
    await IngestionPipeline(pg_store, OLD, CHUNKING).ingest(CORPUS)
    params = {"q": "What is the policy for refunds", "n": 10, "t": "default"}
    async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
        for filters in ({}, {"trust": "official"}):
            cur = await conn.execute(
                "EXPLAIN " + lexical_sql(filtered=bool(filters)), {**params, "f": Jsonb(filters)}
            )
            plan = "\n".join(r[0] for r in await cur.fetchall())
            assert "TopK" in plan, plan
        await conn.execute("SET paradedb.planner_warnings = off")
        cur = await conn.execute(
            "EXPLAIN SELECT chunk_key, pdb.score(chunk_key) AS score FROM chunks "
            "WHERE text ||| %(q)s ORDER BY score DESC, chunk_key LIMIT %(n)s",
            params,
        )
        assert "TopK" not in "\n".join(r[0] for r in await cur.fetchall())
    hits = await pg_store.lexical_search("What is the policy for refunds", 3, tenant="default")
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


async def test_searches_run_without_parallel_workers_by_default(migrated_url: str) -> None:
    async def setting(store: PostgresChunkStore) -> str:
        async with store._pool.connection() as conn:
            cur = await conn.execute("SHOW max_parallel_workers_per_gather")
            row = await cur.fetchone()
            assert row is not None
            return str(row[0])

    async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
        cur = await conn.execute("SHOW max_parallel_workers_per_gather")
        row = await cur.fetchone()
        assert row is not None
        server_default = str(row[0])
    store = await PostgresChunkStore.connect(migrated_url, max_size=1)
    kept = await PostgresChunkStore.connect(migrated_url, max_size=1, parallel_workers=None)
    try:
        assert await setting(store) == "0"
        assert await setting(kept) == server_default
        await IngestionPipeline(store, OLD, CHUNKING).ingest(CORPUS[:1])  # still writable
    finally:
        await store.close()
        await kept.close()
