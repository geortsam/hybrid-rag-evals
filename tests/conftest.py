import asyncio
import importlib.util
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hybrid_rag._async import loop_factory
from hybrid_rag.config import RetrievalSettings
from hybrid_rag.domain.models import Chunk, ChunkingConfig, DocumentIn, ScoredChunk
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.memory import InMemoryChunkStore

DIMS = 256
REPO_ROOT = Path(__file__).resolve().parents[1]
PRICING_FILE = REPO_ROOT / "config" / "pricing.yaml"

# The browser tests need the optional `browser` extra; without it they are not collected.
collect_ignore = [] if importlib.util.find_spec("playwright") else ["browser"]


def scored_chunk(
    doc_id: str = "doc",
    ordinal: int = 0,
    text: str = "Some passage text.",
    *,
    rank: int = 1,
    rerank: float | None = 0.9,
    tokens: int | None = None,
    title: str = "Doc",
    section: tuple[str, ...] = (),
) -> ScoredChunk:
    chunk = Chunk(
        doc_id=doc_id,
        chunk_id=f"c{ordinal:04d}",
        ordinal=ordinal,
        doc_title=title,
        text=text,
        char_start=0,
        char_end=len(text),
        token_count=tokens or max(1, len(text.split())),
        section_path=section,
    )
    return ScoredChunk(
        chunk=chunk,
        dense_rank=rank,
        rrf_score=1 / (60 + rank),
        rerank_score=rerank,
        final_rank=rank,
    )


def pytest_asyncio_loop_factories(
    config: pytest.Config, item: pytest.Item
) -> dict[str, Callable[[], asyncio.AbstractEventLoop]]:
    # psycopg async cannot use Windows' default Proactor loop (same rule as the CLI).
    return {"loop": loop_factory() or asyncio.new_event_loop}


CORPUS: tuple[DocumentIn, ...] = (
    DocumentIn(
        doc_id="billing",
        title="Billing",
        text=(
            "# Billing\n\n## Refunds\n\nCustomers can request a refund within 30 days of "
            "purchase. Refunds are issued to the original payment method within 5 business "
            "days.\n\n## Invoices\n\nInvoices are emailed on the first day of each month. "
            "Enterprise plans can be invoiced annually.\n"
        ),
        metadata={"team": "finance"},
    ),
    DocumentIn(
        doc_id="errors",
        title="Error codes",
        text=(
            "# Error codes\n\nError E-4012 means the API key has expired. Rotate the key in "
            "the dashboard under Settings > API keys.\n\nError E-5003 indicates the upstream "
            "model timed out; retry with exponential backoff.\n"
        ),
        metadata={"team": "platform"},
    ),
    DocumentIn(
        doc_id="security",
        title="Security",
        text=(
            "# Security\n\nAll data is encrypted at rest with AES-256 and in transit with "
            "TLS 1.3. Access to production systems requires hardware security keys.\n"
        ),
        metadata={"team": "security"},
    ),
    DocumentIn(
        doc_id="onboarding",
        title="Onboarding",
        text=(
            "# Onboarding\n\nNew employees receive a laptop on their first day. The IT team "
            "configures single sign-on before arrival.\n"
        ),
        metadata={"team": "people"},
    ),
)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimensions=DIMS)


@pytest.fixture
def reranker() -> OverlapReranker:
    return OverlapReranker()


@pytest.fixture
def memory_store() -> InMemoryChunkStore:
    return InMemoryChunkStore()


@pytest.fixture
def chunking() -> ChunkingConfig:
    return ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")


@pytest.fixture
def retrieval_settings() -> RetrievalSettings:
    return RetrievalSettings(dense_k=20, lexical_k=20, rerank_candidates=20, rerank_top_n=5)


class FrozenClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> FrozenClock:
    return FrozenClock()


@pytest.fixture
async def ingested_store(
    memory_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    chunking: ChunkingConfig,
    clock: FrozenClock,
) -> InMemoryChunkStore:
    await IngestionPipeline(memory_store, embedder, chunking, clock=clock).ingest(CORPUS)
    return memory_store
