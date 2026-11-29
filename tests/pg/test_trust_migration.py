import shutil
from pathlib import Path

import psycopg
import pytest

from hybrid_rag.domain.models import TRUST_KEY, ChunkingConfig, DocumentIn, Metadata
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.migrations import migrate
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS

pytestmark = pytest.mark.pg

DOC = DocumentIn(doc_id="billing", title="Billing", text="Refunds take 10 business days.")
CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")


async def test_rows_from_before_trust_tiers_are_tagged_official(
    pg_url: str, tmp_path: Path
) -> None:
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA public CASCADE")
        await conn.execute("CREATE SCHEMA public")
    before = tmp_path / "migrations"
    before.mkdir()
    shutil.copy(MIGRATIONS / "0001_init.sql", before / "0001_init.sql")
    await migrate(pg_url, before, embedding_model=EMBED_MODEL, embedding_dim=DIMS)

    store = await PostgresChunkStore.connect(pg_url, DIMS, max_size=2)
    try:
        await IngestionPipeline(store, HashingEmbedder(DIMS), CHUNKING).ingest([DOC])
        async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
            # What a database written by the previous release looks like.
            await conn.execute("UPDATE chunks SET metadata = metadata - 'trust'")
            await conn.execute("UPDATE documents SET metadata = metadata - 'trust'")
        official: Metadata = {TRUST_KEY: "official"}
        assert await store.lexical_search("refunds", 5, official) == []

        applied = await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
        assert applied[0] == "0002_trust_tiers"  # later migrations may follow
        assert [h.chunk.doc_id for h in await store.lexical_search("refunds", 5, official)] == [
            "billing"
        ]
        doc = await store.get_document("billing")
        assert doc is not None and doc.metadata[TRUST_KEY] == "official"
        # The upgrade must not force re-embedding: the fingerprint is unchanged.
        [outcome] = await IngestionPipeline(store, HashingEmbedder(DIMS), CHUNKING).ingest([DOC])
        assert outcome.status == "unchanged"
    finally:
        await store.close()
