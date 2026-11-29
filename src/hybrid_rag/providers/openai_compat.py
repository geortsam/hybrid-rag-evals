"""OpenAI-compatible adapters: OpenAI, Ollama, vLLM, TGI, LiteLLM, Together, ...

Only ``/v1/embeddings`` lives here in Phase 2; chat completion is added with generation.
"""

import math
from collections.abc import Sequence

import openai
from openai import AsyncOpenAI

from hybrid_rag.config import EmbeddingSettings
from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import Embeddings, ProviderError, reported_cost

_PROVIDER = "openai_compatible"


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        raise ProviderError(_PROVIDER, "endpoint returned a zero vector")
    return [x / norm for x in vector]


def make_client(
    base_url: str | None, api_key: str | None, timeout_s: float, max_retries: int
) -> AsyncOpenAI:
    # Local servers ignore the key, but the SDK refuses to start without one.
    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key or "not-needed",
        timeout=timeout_s,
        max_retries=max_retries,
    )


class OpenAICompatibleEmbedder:
    """Batched embeddings with dimension checks and asymmetric task prefixes."""

    def __init__(self, settings: EmbeddingSettings, client: AsyncOpenAI | None = None) -> None:
        self._s = settings
        key = settings.api_key.get_secret_value() if settings.api_key else None
        self._owns_client = client is None
        self._client = client or make_client(
            settings.base_url, key, settings.timeout_s, settings.max_retries
        )

    @property
    def model(self) -> str:
        return self._s.model

    @property
    def dimensions(self) -> int:
        return self._s.dimensions

    async def aclose(self) -> None:
        """Close the HTTP client, but only one this adapter created itself."""
        if self._owns_client:
            await self._client.close()

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        return await self._embed([self._s.document_prefix + t for t in texts])

    async def embed_query(self, text: str) -> Embeddings:
        return await self._embed([self._s.query_prefix + text])

    async def _embed(self, texts: list[str]) -> Embeddings:
        if not texts:
            return Embeddings(vectors=[], usage=TokenUsage(model=self.model))
        vectors: list[list[float]] = []
        prompt_tokens = 0
        costs: list[float | None] = []
        for start in range(0, len(texts), self._s.batch_size):
            batch = texts[start : start + self._s.batch_size]
            try:
                resp = await self._client.embeddings.create(
                    model=self._s.model, input=batch, encoding_format="float"
                )
            except openai.OpenAIError as exc:
                raise ProviderError(_PROVIDER, f"embedding request failed: {exc}") from exc
            if len(resp.data) != len(batch):
                raise ProviderError(
                    _PROVIDER, f"expected {len(batch)} embeddings, got {len(resp.data)}"
                )
            for item in sorted(resp.data, key=lambda d: d.index):
                if len(item.embedding) != self._s.dimensions:
                    raise ProviderError(
                        _PROVIDER,
                        f"model {self._s.model!r} returned dim {len(item.embedding)}, "
                        f"configured HRAG_EMBEDDING__DIMENSIONS={self._s.dimensions}",
                    )
                vectors.append(l2_normalize(item.embedding))
            if resp.usage is not None:
                prompt_tokens += resp.usage.prompt_tokens
            costs.append(reported_cost(resp.usage))
        # A partial sum would understate spend; fall back to the price table instead.
        cost = None if None in costs else sum(c for c in costs if c is not None)
        return Embeddings(
            vectors=vectors,
            usage=TokenUsage(model=self.model, prompt_tokens=prompt_tokens, reported_cost_usd=cost),
        )
