"""In-process store: exact cosine search over a numpy matrix + BM25 inverted index.

Used by unit/integration tests and demos. Exact (brute-force) dense search makes it a
useful oracle for checking HNSW recall of the Postgres backend.
"""

import asyncio
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from hybrid_rag.domain.models import Chunk, Document, Metadata
from hybrid_rag.storage.base import SearchHit, StoreError
from hybrid_rag.storage.bm25 import BM25Index


def matches(metadata: Metadata, filters: Metadata | None) -> bool:
    return not filters or all(metadata.get(k) == v for k, v in filters.items())


class InMemoryChunkStore:
    def __init__(self, dimensions: int) -> None:
        self._dims = dimensions
        self._docs: dict[str, Document] = {}
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, npt.NDArray[np.float32]] = {}
        self._by_doc: dict[str, list[str]] = {}
        self._bm25 = BM25Index()
        self._lock = asyncio.Lock()
        self._matrix: npt.NDArray[np.float32] | None = None
        self._matrix_keys: list[str] = []

    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise StoreError("chunks and embeddings must align")
        vecs = [np.asarray(e, dtype=np.float32) for e in embeddings]
        for v in vecs:
            if v.shape != (self._dims,):
                raise StoreError(f"embedding has shape {v.shape}, store expects ({self._dims},)")
        for c in chunks:
            if c.doc_id != document.doc_id:
                raise StoreError(f"chunk {c.key} does not belong to {document.doc_id}")
        async with self._lock:
            self._drop(document.doc_id)
            self._docs[document.doc_id] = document
            self._by_doc[document.doc_id] = [c.key for c in chunks]
            for c, v in zip(chunks, vecs, strict=True):
                norm = float(np.linalg.norm(v))
                self._chunks[c.key] = c
                self._vectors[c.key] = v / norm if norm else v
                self._bm25.add(c.key, c.text)
            self._matrix = None

    def _drop(self, doc_id: str) -> bool:
        keys = self._by_doc.pop(doc_id, None)
        existed = self._docs.pop(doc_id, None) is not None
        for key in keys or []:
            self._chunks.pop(key, None)
            self._vectors.pop(key, None)
            self._bm25.remove(key)
        self._matrix = None
        return existed

    async def get_document(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    async def delete_document(self, doc_id: str) -> bool:
        async with self._lock:
            return self._drop(doc_id)

    async def count_chunks(self, doc_id: str | None = None) -> int:
        if doc_id is None:
            return len(self._chunks)
        return len(self._by_doc.get(doc_id, []))

    async def get_chunks(self, keys: Sequence[str]) -> dict[str, Chunk]:
        return {k: self._chunks[k] for k in keys if k in self._chunks}

    async def dense_search(
        self, embedding: Sequence[float], k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        q = np.asarray(embedding, dtype=np.float32)
        if q.shape != (self._dims,):
            raise StoreError(f"query embedding has shape {q.shape}, expected ({self._dims},)")
        if not self._chunks or k <= 0:
            return []
        if self._matrix is None:
            self._matrix_keys = sorted(self._vectors)
            self._matrix = np.stack([self._vectors[key] for key in self._matrix_keys])
        norm = float(np.linalg.norm(q))
        sims = self._matrix @ (q / norm if norm else q)
        ranked = sorted(
            (
                (float(s), key)
                for s, key in zip(sims.tolist(), self._matrix_keys, strict=True)
                if matches(self._chunks[key].metadata, filters)
            ),
            key=lambda sk: (-sk[0], sk[1]),
        )
        return [SearchHit(self._chunks[key], score) for score, key in ranked[:k]]

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        allow = (lambda key: matches(self._chunks[key].metadata, filters)) if filters else None
        return [SearchHit(self._chunks[key], s) for key, s in self._bm25.search(query, k, allow)]

    async def close(self) -> None:
        return None
