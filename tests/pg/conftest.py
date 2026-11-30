"""Real-Postgres fixtures. Run with ``pytest -m pg``.

Uses ``HRAG_TEST_DATABASE_URL`` when set (e.g. the compose ``db`` service - the database
is wiped), otherwise starts a throwaway ParadeDB container via testcontainers.
"""

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from hybrid_rag._async import run
from hybrid_rag.storage.migrations import migrate
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
# Must match the default in docker-compose.yml (checked by tests/unit/test_deploy_config.py).
PINNED_IMAGE = (
    "paradedb/paradedb:0.27.1-pg18"
    "@sha256:5b4acb9de782433c2c990d2285dcc66db7bf85a1f3b2bc2025ac4660408193e3"
)
IMAGE = os.environ.get("PARADEDB_IMAGE", PINNED_IMAGE)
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
def migrated_url(pg_url: str) -> str:
    """A freshly migrated database. Sync, on a selector loop, so sync tests (CLI) can use it
    on Windows too: there, pytest-asyncio's loop hook only covers async tests."""
    import psycopg

    async def reset_and_migrate() -> None:
        async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
            await conn.execute("DROP SCHEMA public CASCADE")
            await conn.execute("CREATE SCHEMA public")
        await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)

    run(reset_and_migrate())
    return pg_url


@pytest.fixture
async def pg_store(migrated_url: str) -> AsyncIterator[PostgresChunkStore]:
    store = await PostgresChunkStore.connect(migrated_url, max_size=4)
    try:
        yield store
    finally:
        await store.close()
