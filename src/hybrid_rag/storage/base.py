"""The storage contract. Both backends must pass ``tests/contract/store_contract.py``.

Vectors live in *embedding spaces*: one per embedding model (see :class:`SpaceSpec`). One
space is active and serves queries; a new one is filled in the background and switched to
in one step, and the old one stays on standby for rollback. Every write carries a vector per
chunk for every live space, so no space ever falls behind once it exists.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hybrid_rag.domain.models import (
    Chunk,
    Document,
    EmbeddingSpace,
    Metadata,
    SpaceSpec,
    SpaceStatus,
)

HNSW_MAX_DIMS = 2000  # pgvector HNSW limit for `vector`; larger models need halfvec

SpaceVectors = Mapping[int, Sequence[Sequence[float]]]
"""space_id -> one vector per chunk, in chunk order."""


class StoreError(RuntimeError):
    pass


class SpaceError(StoreError):
    """An embedding-space operation is not allowed in the current state."""


class SpacesChangedError(StoreError):
    """A write did not carry vectors for exactly the live spaces (one was created or dropped
    since the caller looked). Re-read the spaces, embed for the new set, and retry."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


@runtime_checkable
class ChunkStore(Protocol):
    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], vectors: SpaceVectors
    ) -> None:
        """Atomically replace a document and *all* of its chunks.

        ``vectors`` must hold one vector per chunk for every live space, else
        :class:`SpacesChangedError`; the check and the write are one transaction.
        """
        ...

    async def get_document(self, doc_id: str) -> Document | None: ...

    async def set_fingerprint(self, doc_id: str, old: str, new: str) -> bool:
        """Replace a document's ingest fingerprint if it is still ``old``."""
        ...

    async def delete_document(self, doc_id: str) -> bool: ...

    async def count_chunks(self, doc_id: str | None = None) -> int: ...

    async def get_chunks(self, keys: Sequence[str]) -> dict[str, Chunk]: ...

    async def sample_chunks(self, limit: int) -> list[Chunk]:
        """A deterministic spread of chunks (ordered by a hash of the key), for smoke tests."""
        ...

    async def dense_search(
        self,
        embedding: Sequence[float],
        k: int,
        filters: Metadata | None = None,
        *,
        space_id: int,
    ) -> list[SearchHit]:
        """Top-k by cosine similarity (descending) within one space. Ties broken by key."""
        ...

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        """Top-k by BM25 (descending). Only chunks matching >= 1 query term are returned."""
        ...

    # ------------------------------------------------------------- embedding spaces ---

    async def list_spaces(self) -> list[EmbeddingSpace]:
        """Every live space, oldest first."""
        ...

    async def create_space(self, spec: SpaceSpec, *, active: bool = False) -> EmbeddingSpace:
        """Register a space in state ``building`` (``active`` only for the first space of an
        empty store). A live space with the same spec is an error."""
        ...

    async def space_status(self, space_id: int) -> SpaceStatus: ...

    async def chunks_missing_vectors(self, space_id: int, limit: int) -> list[Chunk]:
        """Chunks with no vector in this space yet, in key order: the backfill's work list."""
        ...

    async def put_vectors(self, space_id: int, vectors: Mapping[str, Sequence[float]]) -> int:
        """Backfill: add vectors for chunks that still lack one. Never overwrites (a write
        since then already carries a fresh vector) and skips chunks deleted meanwhile.
        Returns how many were added."""
        ...

    async def build_index(self, space_id: int) -> None:
        """Build the space's ANN index without blocking writes. Idempotent."""
        ...

    async def activate_space(self, space_id: int) -> EmbeddingSpace:
        """Make a complete space the active one; the previous active space goes to standby."""
        ...

    async def drop_space(self, space_id: int) -> None:
        """Delete a building or standby space and its vectors. The active one cannot be."""
        ...

    async def close(self) -> None: ...
