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

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the query, in [0, 1], in input order."""
        ...
