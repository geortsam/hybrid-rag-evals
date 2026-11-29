"""Process-wide component graph, built once in the app lifespan (or injected by tests)."""

from dataclasses import dataclass, field
from datetime import datetime

from hybrid_rag.auth.keys import ApiKeyRecord
from hybrid_rag.auth.ratelimit import RateLimiter, TokenBucketLimiter
from hybrid_rag.auth.store import InMemoryKeyStore, KeyStore, PostgresKeyStore
from hybrid_rag.config import AuthSettings, Settings
from hybrid_rag.factory import (
    build_embedder,
    build_llm,
    build_reranker,
    build_retriever,
    build_store,
)
from hybrid_rag.generation.answerer import GroundedAnswerer
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.base import EmbeddingProvider, Reranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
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
    keys: KeyStore = field(default_factory=InMemoryKeyStore)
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
    ) -> "Container":
        pricing = pricing or PriceTable.load(settings.pricing_file)
        retriever = build_retriever(settings, store, embedder, reranker)
        return cls(
            settings=settings,
            store=store,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            retriever=retriever,
            ingestion=IngestionPipeline(store, embedder, settings.chunking),
            answerer=GroundedAnswerer(
                retriever,
                llm,
                generation=settings.generation,
                abstention=settings.abstention,
                pricing=pricing,
            ),
            pricing=pricing,
            keys=keys or InMemoryKeyStore(static_records(settings.auth)),
            limiter=limiter or TokenBucketLimiter(burst=settings.auth.burst),
        )

    @classmethod
    async def build(cls, settings: Settings) -> "Container":
        store = await build_store(settings)
        keys: KeyStore | None = None
        if settings.auth.enabled and settings.store.backend == "postgres":
            keys = await PostgresKeyStore.connect(
                settings.database.url, static_records(settings.auth)
            )
        return cls.assemble(
            settings,
            store=store,
            embedder=build_embedder(settings.embedding),
            reranker=build_reranker(settings.reranker),
            llm=build_llm(settings.llm),
            keys=keys,
        )

    async def aclose(self) -> None:
        await self.store.close()
        await self.keys.close()
        for component in (self.reranker, self.embedder, self.llm):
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
        )
        for k in auth.static_keys
    ]
