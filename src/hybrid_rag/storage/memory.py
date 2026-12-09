"""In-process store: exact cosine search over a numpy matrix + BM25 inverted index.

Used by unit/integration tests and demos. Exact (brute-force) dense search makes it a
useful oracle for checking HNSW recall of the Postgres backend. Everything is keyed by
storage ids and keys, which include the tenant.
"""

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt

from hybrid_rag.domain.models import (
    Chunk,
    Document,
    EmbeddingSpace,
    Metadata,
    SpaceSpec,
    SpaceStatus,
    storage_id,
)
from hybrid_rag.storage.base import (
    MAX_DIMS,
    SearchHit,
    SpaceError,
    SpacesChangedError,
    SpaceVectors,
    StoreError,
)
from hybrid_rag.storage.bm25 import BM25Index

Vector = npt.NDArray[np.float32]


def matches(metadata: Metadata, filters: Metadata | None) -> bool:
    return not filters or all(metadata.get(k) == v for k, v in filters.items())


def _unit(v: Sequence[float], dims: int) -> Vector:
    vec = np.asarray(v, dtype=np.float32)
    if vec.shape != (dims,):
        raise StoreError(f"embedding has shape {vec.shape}, space expects ({dims},)")
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


class _Space:
    def __init__(self, info: EmbeddingSpace) -> None:
        self.info = info
        self.vectors: dict[str, Vector] = {}
        self.matrix: Vector | None = None
        self.matrix_keys: list[str] = []


class InMemoryChunkStore:
    """Starts with no embedding space: the first one is created from the configured model
    (see :class:`~hybrid_rag.spaces.router.SpaceRouter`), as `db migrate` does in Postgres."""

    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}  # by storage id
        self._chunks: dict[str, Chunk] = {}  # by storage key
        self._by_doc: dict[str, list[str]] = {}  # storage id -> storage keys
        self._spaces: dict[int, _Space] = {}
        self._next_space = 1
        self._bm25 = BM25Index()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ writes ---

    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], vectors: SpaceVectors
    ) -> None:
        for c in chunks:
            if c.doc_id != document.doc_id or c.tenant != document.tenant:
                raise StoreError(f"chunk {c.storage_key} does not belong to {document.storage_id}")
        async with self._lock:
            if not self._spaces:
                raise SpaceError("no embedding space yet: create one before writing")
            if set(vectors) != set(self._spaces):
                raise SpacesChangedError(
                    f"vectors for spaces {sorted(vectors)}, live spaces {sorted(self._spaces)}"
                )
            units: dict[int, list[Vector]] = {}
            for sid, vecs in vectors.items():
                if len(vecs) != len(chunks):
                    raise StoreError("chunks and embeddings must align")
                dims = self._spaces[sid].info.dimensions
                units[sid] = [_unit(v, dims) for v in vecs]
            sid_ = document.storage_id
            self._drop(sid_)
            self._docs[sid_] = document
            self._by_doc[sid_] = [c.storage_key for c in chunks]
            for i, c in enumerate(chunks):
                self._chunks[c.storage_key] = c
                self._bm25.add(c.storage_key, c.text)
                for sid, space in self._spaces.items():
                    space.vectors[c.storage_key] = units[sid][i]
            self._invalidate()

    def _drop(self, stored_id: str) -> bool:
        keys = self._by_doc.pop(stored_id, None)
        existed = self._docs.pop(stored_id, None) is not None
        for key in keys or []:
            self._chunks.pop(key, None)
            self._bm25.remove(key)
            for space in self._spaces.values():
                space.vectors.pop(key, None)
        self._invalidate()
        return existed

    def _invalidate(self) -> None:
        for space in self._spaces.values():
            space.matrix = None

    async def set_fingerprint(self, doc_id: str, old: str, new: str, *, tenant: str) -> bool:
        async with self._lock:
            stored = storage_id(tenant, doc_id)
            doc = self._docs.get(stored)
            if doc is None or doc.ingest_fingerprint != old:
                return False
            self._docs[stored] = doc.model_copy(update={"ingest_fingerprint": new})
            return True

    async def delete_document(self, doc_id: str, *, tenant: str) -> bool:
        async with self._lock:
            return self._drop(storage_id(tenant, doc_id))

    # ------------------------------------------------------------------- reads ---

    async def get_document(self, doc_id: str, *, tenant: str) -> Document | None:
        return self._docs.get(storage_id(tenant, doc_id))

    async def count_chunks(self, doc_id: str | None = None, *, tenant: str | None = None) -> int:
        if doc_id is not None:
            if tenant is None:
                raise StoreError("counting a document's chunks needs its tenant")
            return len(self._by_doc.get(storage_id(tenant, doc_id), []))
        if tenant is None:
            return len(self._chunks)
        return sum(1 for c in self._chunks.values() if c.tenant == tenant)

    async def get_chunks(self, keys: Sequence[str], *, tenant: str) -> dict[str, Chunk]:
        found: dict[str, Chunk] = {}
        for key in keys:
            doc_id, _, chunk_id = key.rpartition(":")
            chunk = self._chunks.get(f"{storage_id(tenant, doc_id)}:{chunk_id}")
            if chunk is not None:
                found[key] = chunk
        return found

    async def sample_chunks(self, limit: int) -> list[Chunk]:
        keys = sorted(self._chunks, key=lambda k: hashlib.md5(k.encode()).hexdigest())
        return [self._chunks[k] for k in keys[:limit]]

    async def dense_search(
        self,
        embedding: Sequence[float],
        k: int,
        filters: Metadata | None = None,
        *,
        space_id: int,
        tenant: str,
    ) -> list[SearchHit]:
        space = self._space(space_id)
        q = np.asarray(embedding, dtype=np.float32)
        if q.shape != (space.info.dimensions,):
            raise StoreError(
                f"query embedding has shape {q.shape}, expected ({space.info.dimensions},)"
            )
        if not space.vectors or k <= 0:
            return []
        if space.matrix is None:
            space.matrix_keys = sorted(space.vectors)
            space.matrix = np.stack([space.vectors[key] for key in space.matrix_keys])
        norm = float(np.linalg.norm(q))
        sims = space.matrix @ (q / norm if norm else q)
        ranked = sorted(
            (
                (float(s), self._chunks[key].key, key)
                for s, key in zip(sims.tolist(), space.matrix_keys, strict=True)
                if self._visible(key, tenant, filters)
            ),
            key=lambda sk: (-sk[0], sk[1]),
        )
        return [SearchHit(self._chunks[key], score) for score, _, key in ranked[:k]]

    def _visible(self, key: str, tenant: str, filters: Metadata | None) -> bool:
        chunk = self._chunks[key]
        return chunk.tenant == tenant and matches(chunk.metadata, filters)

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None, *, tenant: str
    ) -> list[SearchHit]:
        hits = self._bm25.search(query, k, lambda key: self._visible(key, tenant, filters))
        return [SearchHit(self._chunks[key], s) for key, s in hits]

    # ------------------------------------------------------------- embedding spaces ---

    def _space(self, space_id: int) -> _Space:
        space = self._spaces.get(space_id)
        if space is None:
            raise SpaceError(f"no embedding space {space_id}")
        return space

    async def list_spaces(self) -> list[EmbeddingSpace]:
        return [s.info for _, s in sorted(self._spaces.items())]

    async def create_space(self, spec: SpaceSpec, *, active: bool = False) -> EmbeddingSpace:
        if spec.dimensions > MAX_DIMS:
            raise SpaceError(f"{spec.describe()} exceeds the limit of {MAX_DIMS} dims")
        async with self._lock:
            if any(s.info.spec == spec for s in self._spaces.values()):
                raise SpaceError(f"a space for {spec.describe()} already exists")
            if active and self._spaces:
                raise SpaceError("only the first space of a store can start active")
            if active and self._chunks:
                raise SpaceError("a store with chunks needs a backfill before a space is active")
            now = datetime.now(UTC)
            info = EmbeddingSpace(
                **spec.model_dump(),
                space_id=self._next_space,
                state="active" if active else "building",
                created_at=now,
                activated_at=now if active else None,
            )
            self._next_space += 1
            self._spaces[info.space_id] = _Space(info)
            return info

    async def space_status(self, space_id: int) -> SpaceStatus:
        space = self._space(space_id)
        missing = sum(1 for key in self._chunks if key not in space.vectors)
        return SpaceStatus(
            space=space.info, chunks=len(self._chunks), missing=missing, index_ready=True
        )

    async def chunks_missing_vectors(self, space_id: int, limit: int) -> list[Chunk]:
        space = self._space(space_id)
        keys = sorted(k for k in self._chunks if k not in space.vectors)
        return [self._chunks[k] for k in keys[:limit]]

    async def put_vectors(self, space_id: int, vectors: Mapping[str, Sequence[float]]) -> int:
        async with self._lock:
            space = self._space(space_id)
            added = 0
            for key, vec in vectors.items():
                if key in self._chunks and key not in space.vectors:
                    space.vectors[key] = _unit(vec, space.info.dimensions)
                    added += 1
            space.matrix = None
            return added

    async def build_index(self, space_id: int) -> None:
        self._space(space_id)  # exact search: nothing to build

    async def activate_space(self, space_id: int) -> EmbeddingSpace:
        async with self._lock:
            target = self._space(space_id)
            if target.info.state == "active":
                return target.info
            missing = sum(1 for key in self._chunks if key not in target.vectors)
            if missing:
                raise SpaceError(f"space {space_id} lacks vectors for {missing} chunks")
            now = datetime.now(UTC)
            for space in self._spaces.values():
                if space.info.state == "active":
                    space.info = space.info.model_copy(update={"state": "standby"})
            target.info = target.info.model_copy(update={"state": "active", "activated_at": now})
            return target.info

    async def drop_space(self, space_id: int) -> None:
        async with self._lock:
            space = self._space(space_id)
            if space.info.state == "active":
                raise SpaceError("the active space cannot be dropped; activate another first")
            del self._spaces[space_id]

    async def close(self) -> None:
        return None
