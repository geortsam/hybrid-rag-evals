"""Provider protocols.

Adapters translate vendor errors into :class:`ProviderError` so callers can degrade
gracefully on *provider* failures without swallowing programming errors.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hybrid_rag.domain.models import TokenUsage


class ProviderError(RuntimeError):
    """A model endpoint failed, timed out, or returned something unusable."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider


@dataclass(frozen=True, slots=True)
class Embeddings:
    vectors: list[list[float]]
    usage: TokenUsage


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        """Embed passages. Returned vectors are L2-normalised, in input order."""
        ...

    async def embed_query(self, text: str) -> Embeddings:
        """Embed a search query (may use a different task prefix than documents)."""
        ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    async def score(self, query: str, passages: Sequence[str]) -> "Reranked":
        """Relevance of each passage to the query, in [0, 1], in input order, plus usage."""
        ...


@dataclass(frozen=True, slots=True)
class Reranked:
    scores: list[float]
    usage: TokenUsage


def reported_cost(usage: object) -> float | None:
    """The provider-reported cost on an OpenAI-style ``usage`` object, if trustworthy.

    OpenRouter adds ``usage.cost``. With bring-your-own-key (``is_byok``) the upstream bills
    separately, so the figure is incomplete and the price table is used instead.
    """
    if usage is None or getattr(usage, "is_byok", False):
        return None
    cost = getattr(usage, "cost", None)
    if isinstance(cost, bool) or not isinstance(cost, int | float) or cost < 0:
        return None
    return float(cost)
