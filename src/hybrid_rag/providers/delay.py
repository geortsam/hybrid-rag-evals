"""Fake providers that wait like real ones, for load tests.

Real embedding, rerank and chat calls spend almost all their time waiting on the network.
Wrapping the deterministic fakes in an ``asyncio.sleep`` drawn from a measured latency
distribution reproduces that waiting without the cost, so a load test exercises everything
this service controls (HTTP, auth, Postgres, concurrency limits, verification, streaming)
under realistic timing. Delays are log-normal, fitted to a measured median and p95.
"""

import asyncio
import math
import random
from collections.abc import AsyncGenerator, Sequence

from hybrid_rag.config import LatencyPair, SimulatedLatency
from hybrid_rag.providers.base import EmbeddingProvider, Embeddings, Reranked, Reranker
from hybrid_rag.providers.llm import (
    ChatMessage,
    Completion,
    LLMProvider,
    StreamItem,
    text_pieces,
)

_Z95 = 1.6448536269514722  # standard normal 95th percentile


class LatencyModel:
    """Log-normal delays with the given median and 95th percentile, in milliseconds."""

    def __init__(self, pair: LatencyPair, rng: random.Random) -> None:
        median, p95 = pair
        self._mu = math.log(median)
        self._sigma = (math.log(p95) - math.log(median)) / _Z95
        self._rng = rng

    def sample_s(self) -> float:
        return math.exp(self._rng.gauss(self._mu, self._sigma)) / 1000.0


class DelayedEmbedder:
    def __init__(self, inner: EmbeddingProvider, latency: LatencyModel) -> None:
        self._inner = inner
        self._latency = latency

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        await asyncio.sleep(self._latency.sample_s())
        return await self._inner.embed_documents(texts)

    async def embed_query(self, text: str) -> Embeddings:
        await asyncio.sleep(self._latency.sample_s())
        return await self._inner.embed_query(text)


class DelayedReranker:
    def __init__(self, inner: Reranker, latency: LatencyModel) -> None:
        self._inner = inner
        self._latency = latency

    @property
    def name(self) -> str:
        return self._inner.name

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        await asyncio.sleep(self._latency.sample_s())
        return await self._inner.score(query, passages)


class DelayedLLM:
    """Waits a sampled generation time. Streaming spreads it out: ``first_token_share`` of it
    before the first token, the rest evenly between the words, as a real model streams."""

    def __init__(self, inner: LLMProvider, latency: LatencyModel, first_token_share: float) -> None:
        self._inner = inner
        self._latency = latency
        self._first = first_token_share

    @property
    def model(self) -> str:
        return self._inner.model

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        await asyncio.sleep(self._latency.sample_s())
        return await self._inner.complete(messages)

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        total = self._latency.sample_s()
        completion = await self._inner.complete(messages)
        pieces = text_pieces(completion.text)
        await asyncio.sleep(total * self._first)
        gap = total * (1.0 - self._first) / max(1, len(pieces))
        for piece in pieces:
            yield piece
            await asyncio.sleep(gap)
        yield completion


def with_simulated_latency(
    cfg: SimulatedLatency,
    embedder: EmbeddingProvider,
    reranker: Reranker | None,
    llm: LLMProvider,
) -> tuple[EmbeddingProvider, Reranker | None, LLMProvider]:
    """Wrap the configured providers. The caller checks that they are the fakes."""
    rng = random.Random(cfg.seed)
    if cfg.embed_ms is not None:
        embedder = DelayedEmbedder(embedder, LatencyModel(cfg.embed_ms, rng))
    if cfg.rerank_ms is not None and reranker is not None:
        reranker = DelayedReranker(reranker, LatencyModel(cfg.rerank_ms, rng))
    if cfg.generate_ms is not None:
        llm = DelayedLLM(llm, LatencyModel(cfg.generate_ms, rng), cfg.first_token_share)
    return embedder, reranker, llm
