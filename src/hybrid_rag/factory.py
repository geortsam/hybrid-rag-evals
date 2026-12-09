"""Composition root: build concrete components from :class:`Settings`. The only place that
knows which adapter backs which interface."""

from hybrid_rag.config import EmbeddingSettings, LLMSettings, RerankerSettings, Settings
from hybrid_rag.providers.base import EmbeddingProvider, Reranker
from hybrid_rag.providers.llm import LLMProvider
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.spaces.router import SpaceRouter, space_embedders
from hybrid_rag.storage.base import ChunkStore


def build_embedder(s: EmbeddingSettings) -> EmbeddingProvider:
    embedder: EmbeddingProvider
    if s.kind == "fake":
        from hybrid_rag.providers.fakes import HashingEmbedder

        embedder = HashingEmbedder(dimensions=s.dimensions, model=s.model)
    else:
        from hybrid_rag.providers.openai_compat import OpenAICompatibleEmbedder

        embedder = OpenAICompatibleEmbedder(s)
    if s.vector_file is not None:
        from hybrid_rag.providers.vector_file import with_vector_file

        embedder = with_vector_file(embedder, s.vector_file, document_prefix=s.document_prefix)
    return embedder


def reranker_name(s: RerankerSettings) -> str | None:
    """The ``name`` the built reranker will report, without building it (cassette keys)."""
    if s.kind == "none":
        return None
    if s.kind == "fake":
        return "fake-overlap"
    if s.kind == "http":
        return f"http:{s.api_style}:{s.model}"
    return s.model


def llm_model_name(s: LLMSettings) -> str:
    return "fake-extractive" if s.kind == "fake" else s.model


def build_reranker(s: RerankerSettings) -> Reranker | None:
    if s.kind == "none":
        return None
    if s.kind == "fake":
        from hybrid_rag.providers.fakes import OverlapReranker

        return OverlapReranker()
    if s.kind == "http":
        from hybrid_rag.providers.rerankers import HttpReranker

        return HttpReranker(s)
    from hybrid_rag.providers.rerankers import CrossEncoderReranker

    return CrossEncoderReranker(s)


def build_llm(s: LLMSettings) -> LLMProvider:
    if s.kind == "fake":
        from hybrid_rag.generation.fake_llm import ExtractiveLLM

        return ExtractiveLLM()
    if s.kind == "anthropic":
        from hybrid_rag.providers.anthropic_llm import AnthropicLLM

        return AnthropicLLM(s)
    from hybrid_rag.providers.llm import OpenAICompatibleLLM

    return OpenAICompatibleLLM(s)


async def build_store(settings: Settings) -> ChunkStore:
    if settings.store.backend == "memory":
        from hybrid_rag.storage.memory import InMemoryChunkStore

        return InMemoryChunkStore()
    from hybrid_rag.storage.postgres import PostgresChunkStore

    return await PostgresChunkStore.connect(
        settings.database.url,
        min_size=settings.database.pool_min_size,
        max_size=settings.database.pool_max_size,
        parallel_workers=settings.database.parallel_workers_per_query,
    )


def build_retriever(
    settings: Settings,
    store: ChunkStore,
    embedder: EmbeddingProvider | SpaceRouter,
    reranker: Reranker | None,
) -> HybridRetriever:
    return HybridRetriever(store, embedder, reranker, settings.retrieval)


def build_space_router(settings: Settings, store: ChunkStore) -> SpaceRouter:
    """A router over the configured models (HRAG_EMBEDDING__*, HRAG_EMBEDDING_NEXT__*)."""
    nxt = build_embedder(settings.embedding_next) if settings.embedding_next else None
    return SpaceRouter(
        store,
        space_embedders(settings, build_embedder(settings.embedding), nxt),
        refresh_s=settings.spaces.refresh_s,
    )


def build_providers(settings: Settings) -> tuple[EmbeddingProvider, Reranker | None, LLMProvider]:
    """The configured embedder, reranker and LLM, with simulated latency if configured."""
    embedder = build_embedder(settings.embedding)
    reranker = build_reranker(settings.reranker)
    llm = build_llm(settings.llm)
    sim = settings.fake_latency
    if not sim.enabled:
        return embedder, reranker, llm
    real = [
        name
        for name, kind, pair in (
            ("embedding", settings.embedding.kind, sim.embed_ms),
            ("reranker", settings.reranker.kind, sim.rerank_ms),
            ("llm", settings.llm.kind, sim.generate_ms),
        )
        if pair is not None and kind != "fake"
    ]
    if real:
        raise ValueError(
            f"HRAG_FAKE_LATENCY__* only applies to fake providers, but {', '.join(real)} "
            "use real ones"
        )
    from hybrid_rag.providers.delay import with_simulated_latency

    return with_simulated_latency(sim, embedder, reranker, llm)
