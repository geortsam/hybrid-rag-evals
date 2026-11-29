"""The storage contract. Both backends must pass ``tests/contract/store_contract.py``."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hybrid_rag.domain.models import Chunk, Document, Metadata


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


@runtime_checkable
class ChunkStore(Protocol):
    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        """Atomically replace a document and *all* of its chunks."""
        ...

    async def get_document(self, doc_id: str) -> Document | None: ...

    async def delete_document(self, doc_id: str) -> bool: ...

    async def count_chunks(self, doc_id: str | None = None) -> int: ...

    async def get_chunks(self, keys: Sequence[str]) -> dict[str, Chunk]: ...

    async def dense_search(
        self, embedding: Sequence[float], k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        """Top-k by cosine similarity (descending). Ties broken by chunk key."""
        ...

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        """Top-k by BM25 (descending). Only chunks matching >= 1 query term are returned."""
        ...

    async def close(self) -> None: ...
