from pathlib import Path

import pytest

from hybrid_rag.domain.models import TRUST_KEY, ChunkingConfig, DocumentIn, Metadata
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.migrations import migrate
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS
from tests.pg.legacy import migrations_up_to, reset_schema, write_legacy_documents

pytestmark = pytest.mark.pg

DOC = DocumentIn(doc_id="billing", title="Billing", text="Refunds take 10 business days.")
CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")


async def test_rows_from_before_trust_tiers_are_tagged_official(
    pg_url: str, tmp_path: Path
) -> None:
    await reset_schema(pg_url)
    await migrate(
        pg_url, migrations_up_to(tmp_path, "0001"), embedding_model=EMBED_MODEL, embedding_dim=DIMS
    )
    # What a database written by the release before trust tiers looks like.
    await write_legacy_documents(pg_url, [DOC], HashingEmbedder(DIMS), CHUNKING, with_trust=False)

    applied = await migrate(pg_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    assert applied[0] == "0002_trust_tiers"  # later migrations follow
    store = await PostgresChunkStore.connect(pg_url, max_size=2)
    try:
        official: Metadata = {TRUST_KEY: "official"}
        assert [
            h.chunk.doc_id
            for h in await store.lexical_search("refunds", 5, official, tenant="default")
        ] == ["billing"]
        doc = await store.get_document("billing", tenant="default")
        assert doc is not None and doc.metadata[TRUST_KEY] == "official"
        # The upgrade must not force re-embedding: the old fingerprint is still recognised.
        embedder = HashingEmbedder(DIMS)
        [outcome] = await IngestionPipeline(store, embedder, CHUNKING).ingest([DOC])
        assert outcome.status == "unchanged" and embedder.calls == 0
    finally:
        await store.close()
