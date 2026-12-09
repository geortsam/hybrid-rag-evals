"""The storage contract. Both backends must pass ``tests/contract/store_contract.py``.

Vectors live in *embedding spaces*: one per embedding model (see :class:`SpaceSpec`). One
space is active and serves queries; a new one is filled in the background and switched to
in one step, and the old one stays on standby for rollback. Every write carries a vector per
chunk for every live space, so no space ever falls behind once it exists.

Tenants: every document and chunk belongs to one (``Document.tenant``, ``Chunk.tenant``).
Reads and searches take the tenant as a required argument and never return another
tenant's rows, so forgetting to pass it is a TypeError, not a leak. Only the operator paths
(sampling, backfill) span tenants, and the chunks they return carry their tenant.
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

VECTOR_INDEX_MAX_DIMS = 2000
"""pgvector's HNSW limit for full-precision ``vector`` indexes."""
MAX_DIMS = 4000
"""pgvector's HNSW limit for half-precision ``halfvec`` indexes: the largest model a space
can hold. Spaces above :data:`VECTOR_INDEX_MAX_DIMS` are indexed as ``halfvec`` (half the
index size, no truncation); vectors are still stored, and scores computed, in full precision."""


def index_type(dimensions: int) -> str:
    """The pgvector type a space's HNSW index is built on."""
    return "vector" if dimensions <= VECTOR_INDEX_MAX_DIMS else "halfvec"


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
        """Atomically replace a document and *all* of its chunks, in ``document.tenant``.

        ``vectors`` must hold one vector per chunk for every live space, else
        :class:`SpacesChangedError`; the check and the write are one transaction.
        """
        ...

    async def get_document(self, doc_id: str, *, tenant: str) -> Document | None: ...

    async def set_fingerprint(self, doc_id: str, old: str, new: str, *, tenant: str) -> bool:
        """Replace a document's ingest fingerprint if it is still ``old``."""
        ...

    async def delete_document(self, doc_id: str, *, tenant: str) -> bool: ...

    async def count_chunks(self, doc_id: str | None = None, *, tenant: str | None = None) -> int:
        """Chunks of one document of ``tenant`` (both required), or with no ``doc_id``, of
        the whole tenant (every tenant when ``tenant`` is None)."""
        ...

    async def get_chunks(self, keys: Sequence[str], *, tenant: str) -> dict[str, Chunk]:
        """The tenant's chunks with these ``doc_id:chunk_id`` keys; others are left out."""
        ...

    async def sample_chunks(self, limit: int) -> list[Chunk]:
        """A deterministic spread of chunks of every tenant (ordered by a hash of the
        storage key), for smoke tests."""
        ...

    async def dense_search(
        self,
        embedding: Sequence[float],
        k: int,
        filters: Metadata | None = None,
        *,
        space_id: int,
        tenant: str,
    ) -> list[SearchHit]:
        """Top-k of the tenant's chunks by cosine similarity (descending) within one space.
        Ties broken by key."""
        ...

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None, *, tenant: str
    ) -> list[SearchHit]:
        """Top-k of the tenant's chunks by BM25 (descending). Only chunks matching >= 1 query
        term are returned. Term statistics span every tenant, as one index does."""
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
        """Chunks of every tenant with no vector in this space yet, in storage-key order:
        the backfill's work list."""
        ...

    async def put_vectors(self, space_id: int, vectors: Mapping[str, Sequence[float]]) -> int:
        """Backfill: add vectors, keyed by :attr:`Chunk.storage_key`, for chunks that still
        lack one. Never overwrites (a write since then already carries a fresh vector) and
        skips chunks deleted meanwhile. Returns how many were added."""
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
