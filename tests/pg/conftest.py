"""Real-Postgres fixtures. Run with ``pytest -m pg``.

Uses ``HRAG_TEST_DATABASE_URL`` when set (e.g. the compose ``db`` service - the database
is wiped), otherwise starts a throwaway ParadeDB container via testcontainers.
"""

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from hybrid_rag.storage.migrations import migrate
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
IMAGE = os.environ.get("PARADEDB_IMAGE", "paradedb/paradedb:latest")
EMBED_MODEL = "fake-hashing"


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    if url := os.environ.get("HRAG_TEST_DATABASE_URL"):
        yield url
        return
    try:
        try:
            from testcontainers.community.postgres import PostgresContainer
        except ImportError:
            from testcontainers.postgres import PostgresContainer

        container = PostgresContainer(
            IMAGE, username="rag", password="rag", dbname="rag", driver=None
        )
        container.start()
    except Exception as exc:  # docker missing / daemon down
        pytest.skip(f"Postgres unavailable (set HRAG_TEST_DATABASE_URL or start Docker): {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture
async def migrated_url(pg_url: str) -> str:
    import psycopg

    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA public CASCADE")
        await conn.execute("CREATE SCHEMA public")
    await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    return pg_url


@pytest.fixture
async def pg_store(migrated_url: str) -> AsyncIterator[PostgresChunkStore]:
    store = await PostgresChunkStore.connect(migrated_url, DIMS, max_size=4)
    try:
        yield store
    finally:
        await store.close()
