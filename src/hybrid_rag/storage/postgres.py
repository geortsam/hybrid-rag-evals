"""Postgres backend: pgvector HNSW for dense search, ParadeDB ``pg_search`` for BM25.

Query notes
- ``hnsw.ef_search`` defaults to 40, which silently caps results below ``k``; it is raised
  per query. With metadata filters, ``hnsw.iterative_scan`` (pgvector >= 0.8) keeps
  scanning until ``k`` filtered rows are found instead of post-filtering a fixed beam.
- Lexical search uses the ``|||`` match-disjunction operator: the user's question is
  *tokenised*, never parsed as Tantivy query syntax, so ``:``/``+``/``"`` are inert.
"""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from hybrid_rag.domain.models import Chunk, Document, Metadata
from hybrid_rag.storage.base import SearchHit, StoreError
from hybrid_rag.text import word_tokens

_CHUNK_COLS = (
    "chunk_key, doc_id, chunk_id, ordinal, doc_title, text, char_start, char_end, "
    "token_count, section_path, metadata"
)
_DOC_COLS = (
    "doc_id, title, source_uri, mime_type, content_sha256, ingest_fingerprint, metadata, "
    "created_at, updated_at"
)


def _chunk(row: Sequence[Any]) -> Chunk:
    return Chunk(
        doc_id=row[1],
        chunk_id=row[2],
        ordinal=row[3],
        doc_title=row[4],
        text=row[5],
        char_start=row[6],
        char_end=row[7],
        token_count=row[8],
        section_path=tuple(row[9]),
        metadata=row[10],
    )


def _document(row: Sequence[Any]) -> Document:
    return Document(
        doc_id=row[0],
        title=row[1],
        source_uri=row[2],
        mime_type=row[3],
        content_sha256=row[4].strip(),
        ingest_fingerprint=row[5],
        metadata=row[6],
        created_at=row[7],
        updated_at=row[8],
    )


async def _configure(conn: AsyncConnection[Any]) -> None:
    await register_vector_async(conn)


class PostgresChunkStore:
    def __init__(self, pool: AsyncConnectionPool[Any], dimensions: int) -> None:
        self._pool = pool
        self._dims = dimensions

    @classmethod
    async def connect(
        cls, url: str, dimensions: int, *, min_size: int = 1, max_size: int = 10
    ) -> Self:
        """Open a pool. Run migrations first: type registration needs the vector extension."""
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            url, min_size=min_size, max_size=max_size, open=False, configure=_configure
        )
        await pool.open(wait=True, timeout=30.0)
        return cls(pool, dimensions)

    async def close(self) -> None:
        await self._pool.close()

    # ------------------------------------------------------------------ writes ---

    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise StoreError("chunks and embeddings must align")
        rows = []
        for c, e in zip(chunks, embeddings, strict=True):
            if c.doc_id != document.doc_id:
                raise StoreError(f"chunk {c.key} does not belong to {document.doc_id}")
            vec = np.asarray(e, dtype=np.float32)
            if vec.shape != (self._dims,):
                raise StoreError(f"embedding has shape {vec.shape}, store expects ({self._dims},)")
            rows.append(
                (
                    c.key, c.doc_id, c.chunk_id, c.ordinal, c.doc_title, c.text, c.char_start,
                    c.char_end, c.token_count, list(c.section_path), Jsonb(c.metadata), vec,
                )
            )  # fmt: skip
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                f"""
                INSERT INTO documents ({_DOC_COLS})
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title, source_uri = EXCLUDED.source_uri,
                    mime_type = EXCLUDED.mime_type, content_sha256 = EXCLUDED.content_sha256,
                    ingest_fingerprint = EXCLUDED.ingest_fingerprint,
                    metadata = EXCLUDED.metadata, updated_at = EXCLUDED.updated_at
                """,
                (
                    document.doc_id, document.title, document.source_uri, document.mime_type,
                    document.content_sha256, document.ingest_fingerprint,
                    Jsonb(document.metadata), document.created_at, document.updated_at,
                ),
            )  # fmt: skip
            await cur.execute("DELETE FROM chunks WHERE doc_id = %s", (document.doc_id,))
            if rows:
                await cur.executemany(
                    f"INSERT INTO chunks ({_CHUNK_COLS}, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    rows,
                )

    async def delete_document(self, doc_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
            return bool(cur.rowcount > 0)

    # ------------------------------------------------------------------- reads ---

    async def get_document(self, doc_id: str) -> Document | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE doc_id = %s", (doc_id,)
            )
            row = await cur.fetchone()
        return _document(row) if row else None

    async def count_chunks(self, doc_id: str | None = None) -> int:
        async with self._pool.connection() as conn:
            if doc_id is None:
                cur = await conn.execute("SELECT count(*) FROM chunks")
            else:
                cur = await conn.execute("SELECT count(*) FROM chunks WHERE doc_id = %s", (doc_id,))
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def get_chunks(self, keys: Sequence[str]) -> dict[str, Chunk]:
        if not keys:
            return {}
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks WHERE chunk_key = ANY(%s)", (list(keys),)
            )
            rows = await cur.fetchall()
        return {r[0]: _chunk(r) for r in rows}

    async def dense_search(
        self, embedding: Sequence[float], k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        q = np.asarray(embedding, dtype=np.float32)
        if q.shape != (self._dims,):
            raise StoreError(f"query embedding has shape {q.shape}, expected ({self._dims},)")
        if k <= 0:
            return []
        where = "WHERE metadata @> %(f)s" if filters else ""
        sql = f"""
            SELECT * FROM (
                SELECT {_CHUNK_COLS}, 1 - (embedding <=> %(q)s) AS score
                FROM chunks {where}
                ORDER BY embedding <=> %(q)s
                LIMIT %(k)s
            ) hits ORDER BY score DESC, chunk_key
        """
        params: dict[str, Any] = {"q": q, "k": k, "f": Jsonb(filters or {})}
        async with self._pool.connection() as conn, conn.transaction():
            ef_search = max(40, min(1000, 2 * k))
            await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
            if filters:
                await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [SearchHit(_chunk(r), float(r[11])) for r in rows]

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None
    ) -> list[SearchHit]:
        if k <= 0 or not word_tokens(query):
            return []
        where = " AND metadata @> %(f)s" if filters else ""
        sql = f"""
            SELECT {_CHUNK_COLS}, pdb.score(chunk_key) AS score
            FROM chunks
            WHERE text ||| %(q)s{where}
            ORDER BY score DESC, chunk_key
            LIMIT %(k)s
        """
        params: dict[str, Any] = {"q": query, "k": k, "f": Jsonb(filters or {})}
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [SearchHit(_chunk(r), float(r[11])) for r in rows]
