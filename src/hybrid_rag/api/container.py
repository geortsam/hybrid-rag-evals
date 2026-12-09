"""Process-wide component graph, built once in the app lifespan (or injected by tests)."""

from dataclasses import dataclass, field
from datetime import datetime

from hybrid_rag.auth.keys import ApiKeyRecord
from hybrid_rag.auth.ratelimit import RateLimiter, TokenBucketLimiter
from hybrid_rag.auth.store import InMemoryKeyStore, KeyStore, PostgresKeyStore
from hybrid_rag.config import AuthSettings, Settings
from hybrid_rag.factory import (
    build_embedder,
    build_providers,
    build_retriever,
    build_store,
)
from hybrid_rag.generation.answerer import GroundedAnswerer
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.jobs.queue import InMemoryJobQueue, JobQueue, PostgresJobQueue
from hybrid_rag.jobs.worker import IngestWorker
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.base import EmbeddingProvider, Reranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.spaces.router import SpaceRouter, space_embedders
from hybrid_rag.storage.base import ChunkStore


@dataclass
class Container:
    settings: Settings
    store: ChunkStore
    embedder: EmbeddingProvider
    reranker: Reranker | None
    llm: LLMProvider
    retriever: HybridRetriever
    ingestion: IngestionPipeline
    answerer: GroundedAnswerer
    pricing: PriceTable
    spaces: SpaceRouter
    next_embedder: EmbeddingProvider | None = None
    keys: KeyStore = field(default_factory=InMemoryKeyStore)
    jobs: JobQueue = field(default_factory=InMemoryJobQueue)
    limiter: RateLimiter = field(default_factory=lambda: TokenBucketLimiter(burst=20))
    key_touches: dict[str, datetime] = field(default_factory=dict)

    @classmethod
    def assemble(
        cls,
        settings: Settings,
        *,
        store: ChunkStore,
        embedder: EmbeddingProvider,
        reranker: Reranker | None,
        llm: LLMProvider,
        pricing: PriceTable | None = None,
        keys: KeyStore | None = None,
        limiter: RateLimiter | None = None,
        jobs: JobQueue | None = None,
        next_embedder: EmbeddingProvider | None = None,
    ) -> "Container":
        pricing = pricing or PriceTable.load(settings.pricing_file)
        spaces = SpaceRouter(
            store,
            space_embedders(settings, embedder, next_embedder),
            refresh_s=settings.spaces.refresh_s,
        )
        retriever = build_retriever(settings, store, spaces, reranker)
        return cls(
            settings=settings,
            store=store,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            retriever=retriever,
            ingestion=IngestionPipeline(store, spaces, settings.chunking),
            answerer=GroundedAnswerer(
                retriever,
                llm,
                generation=settings.generation,
                abstention=settings.abstention,
                pricing=pricing,
            ),
            pricing=pricing,
            spaces=spaces,
            next_embedder=next_embedder,
            keys=keys or InMemoryKeyStore(static_records(settings.auth)),
            jobs=jobs or InMemoryJobQueue(),
            limiter=limiter or TokenBucketLimiter(burst=settings.auth.burst),
        )

    @classmethod
    async def build(cls, settings: Settings) -> "Container":
        embedder, reranker, llm = build_providers(settings)  # fails fast on bad config
        store = await build_store(settings)
        keys: KeyStore | None = None
        if settings.auth.enabled and settings.store.backend == "postgres":
            keys = await PostgresKeyStore.connect(
                settings.database.url, static_records(settings.auth)
            )
        jobs: JobQueue | None = None
        if settings.store.backend == "postgres":
            jobs = await PostgresJobQueue.connect(settings.database.url)
        return cls.assemble(
            settings,
            store=store,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            keys=keys,
            jobs=jobs,
            next_embedder=(
                build_embedder(settings.embedding_next) if settings.embedding_next else None
            ),
        )

    def worker(self, worker_id: str | None = None) -> IngestWorker:
        return IngestWorker(self.jobs, self.ingestion, self.settings.ingest, worker_id=worker_id)

    async def aclose(self) -> None:
        await self.store.close()
        await self.keys.close()
        await self.jobs.close()
        for component in (self.reranker, self.embedder, self.next_embedder, self.llm):
            closer = getattr(component, "aclose", None)
            if closer is not None:
                await closer()


def static_records(auth: AuthSettings) -> list[ApiKeyRecord]:
    return [
        ApiKeyRecord(
            key_id=f"static:{k.prefix}",
            name=k.name,
            prefix=k.prefix,
            key_sha256=k.key_sha256,
            scopes=k.scopes,
            rate_limit_per_minute=k.rate_limit_per_minute,
            tenant=k.tenant,
        )
        for k in auth.static_keys
    ]
