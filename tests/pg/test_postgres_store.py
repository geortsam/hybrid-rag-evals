import pytest

from hybrid_rag.config import RetrievalSettings
from hybrid_rag.domain.models import ChunkingConfig, RetrievalQuery
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.storage.migrations import MigrationError, migrate
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import CORPUS, DIMS
from tests.contract.store_contract import StoreContract
from tests.pg.conftest import EMBED_MODEL, MIGRATIONS

pytestmark = pytest.mark.pg


class TestPostgresStore(StoreContract):
    @pytest.fixture
    def store(self, pg_store: PostgresChunkStore) -> PostgresChunkStore:
        return pg_store


async def test_migrate_is_idempotent_and_pins_embedding_space(migrated_url: str) -> None:
    again = await migrate(migrated_url, MIGRATIONS, embedding_model=EMBED_MODEL, embedding_dim=DIMS)
    assert again == []
    with pytest.raises(MigrationError, match="embedding spaces are space 1: fake-hashing"):
        await migrate(migrated_url, MIGRATIONS, embedding_model="other", embedding_dim=DIMS)


async def test_rankings_match_in_memory_oracle(pg_store: PostgresChunkStore) -> None:
    """HNSW on a tiny corpus is exact, and pg_search BM25 should agree with ours at the top."""
    embedder = HashingEmbedder(DIMS)
    chunking = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
    mem = InMemoryChunkStore()
    for store in (pg_store, mem):
        await IngestionPipeline(store, embedder, chunking).ingest(CORPUS)

    settings = RetrievalSettings(dense_k=10, lexical_k=10, rerank_candidates=10, rerank_top_n=5)
    for q in ["What does error E-4012 mean?", "refund within 30 days", "hardware security keys"]:
        vec = (await embedder.embed_query(q)).vectors[0]
        pg_dense = [
            h.chunk.key for h in await pg_store.dense_search(vec, 5, space_id=1, tenant="default")
        ]
        mem_dense = [
            h.chunk.key for h in await mem.dense_search(vec, 5, space_id=1, tenant="default")
        ]
        assert pg_dense == mem_dense
        pg_lex = await pg_store.lexical_search(q, 5, tenant="default")
        mem_lex = await mem.lexical_search(q, 5, tenant="default")
        assert pg_lex[0].chunk.key == mem_lex[0].chunk.key
        assert {h.chunk.key for h in pg_lex} == {h.chunk.key for h in mem_lex}

        pg_result = await HybridRetriever(pg_store, embedder, OverlapReranker(), settings).retrieve(
            RetrievalQuery(text=q)
        )
        mem_result = await HybridRetriever(mem, embedder, OverlapReranker(), settings).retrieve(
            RetrievalQuery(text=q)
        )
        assert pg_result.candidates[0].chunk.key == mem_result.candidates[0].chunk.key
