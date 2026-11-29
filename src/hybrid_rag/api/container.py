"""Process-wide component graph, built once in the app lifespan (or injected by tests)."""

from dataclasses import dataclass

from hybrid_rag.config import Settings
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
        )

    @classmethod
    async def build(cls, settings: Settings) -> "Container":
        store = await build_store(settings)
        return cls.assemble(
            settings,
            store=store,
            embedder=build_embedder(settings.embedding),
            reranker=build_reranker(settings.reranker),
            llm=build_llm(settings.llm),
        )

    async def aclose(self) -> None:
        await self.store.close()
        for component in (self.reranker, self.embedder, self.llm):
            closer = getattr(component, "aclose", None)
            if closer is not None:
                await closer()
