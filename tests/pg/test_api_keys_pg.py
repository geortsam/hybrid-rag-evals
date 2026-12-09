"""API keys stored in Postgres: the table, the CLI, and the HTTP check end to end."""

import json

import httpx
import psycopg
import pytest
from typer.testing import CliRunner

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.auth.keys import generate_key, matches
from hybrid_rag.auth.store import PostgresKeyStore
from hybrid_rag.cli import app
from hybrid_rag.config import Settings
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

pytestmark = pytest.mark.pg


async def test_key_table_lifecycle(migrated_url: str) -> None:
    store = await PostgresKeyStore.connect(migrated_url, max_size=1)
    try:
        new = generate_key("svc", ("query", "ingest"), rate_limit_per_minute=30)
        await store.create(new.record)
        found = await store.get_by_prefix(new.record.prefix)
        assert found is not None and matches(new.key, found)
        assert found.scopes == ("query", "ingest") and found.rate_limit_per_minute == 30
        assert found.created_at is not None and found.revoked_at is None
        await store.touch(found.key_id, found.created_at)
        revoked = await store.revoke(new.record.prefix)
        assert revoked is not None and revoked.revoked_at is not None
        assert [r.name for r in await store.list()] == ["svc"]
        async with await psycopg.AsyncConnection.connect(migrated_url) as conn:
            cur = await conn.execute(
                "SELECT count(*) FROM api_keys WHERE key_sha256 = %s", (new.key,)
            )
            assert (await cur.fetchone()) == (0,)  # the plaintext key is not stored
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    "INSERT INTO api_keys (key_id, name, prefix, key_sha256, scopes, tenant) "
                    "VALUES ('x', 'x', 'abcdef12', %s, ARRAY['superuser'], 'default')",
                    ("0" * 64,),
                )
    finally:
        await store.close()


def test_cli_creates_lists_and_revokes(migrated_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRAG_STORE__BACKEND", "postgres")
    monkeypatch.setenv("HRAG_DATABASE__URL", migrated_url)
    runner = CliRunner()
    created = runner.invoke(app, ["keys", "create", "--name", "ci", "--scope", "ingest"])
    assert created.exit_code == 0, created.output
    out = json.loads(created.stdout.strip().splitlines()[-1])
    assert out["key"].startswith("hrag_") and out["scopes"] == ["ingest"]
    assert "key_sha256" not in out

    listed = runner.invoke(app, ["keys", "list"])
    assert listed.exit_code == 0 and out["key"] not in listed.stdout
    assert json.loads(listed.stdout.strip())["name"] == "ci"

    revoked = runner.invoke(app, ["keys", "revoke", out["prefix"]])
    assert revoked.exit_code == 0 and json.loads(revoked.stdout)["revoked_at"]
    assert runner.invoke(app, ["keys", "revoke", "ffffffff"]).exit_code == 1
    assert runner.invoke(app, ["keys", "create", "--name", "x", "--scope", "root"]).exit_code != 0


async def test_http_auth_against_postgres_keys(
    migrated_url: str, pg_store: PostgresChunkStore
) -> None:
    keys = await PostgresKeyStore.connect(migrated_url, max_size=1)
    new = generate_key("reader", ("query",))
    await keys.create(new.record)
    settings = Settings.model_validate(
        {
            "store": {"backend": "postgres"},
            "embedding": {"kind": "fake", "model": "fake-hashing", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
            "auth": {"enabled": True},
        }
    )
    container = Container.assemble(
        settings,
        store=pg_store,
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
        keys=keys,
    )
    await container.ingestion.ingest(list(CORPUS))
    transport = httpx.ASGITransport(app=create_app(container=container))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://pg") as client:
            q = {"question": "When are refunds issued?"}
            auth = {"Authorization": f"Bearer {new.key}"}
            assert (await client.post("/v1/query", json=q)).status_code == 401
            assert (await client.post("/v1/query", json=q, headers=auth)).status_code == 200
            await keys.revoke(new.record.key_id)
            assert (await client.post("/v1/query", json=q, headers=auth)).status_code == 401
        record = await keys.get_by_prefix(new.record.prefix)
        assert record is not None and record.last_used_at is not None
    finally:
        await keys.close()
