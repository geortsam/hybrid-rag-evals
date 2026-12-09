"""Postgres backend: pgvector HNSW for dense search, ParadeDB ``pg_search`` for BM25.

Query notes
- Vectors live in ``chunk_embeddings``, one row per (space, chunk), in an untyped ``vector``
  column. Each space has a partial HNSW index on ``embedding::vector(<dims>)`` for its own
  rows; queries repeat that exact expression and a literal ``space_id`` so the planner can
  use it (a bound parameter would hide which partial index applies).
- Spaces above 2,000 dimensions are indexed on ``embedding::halfvec(<dims>)``: pgvector's
  HNSW takes up to 2,000 dimensions as ``vector`` and 4,000 as ``halfvec``. The index finds
  the candidates in half precision; their scores are computed again in full precision.
- ``hnsw.ef_search`` defaults to 40, which silently caps results below ``k``; it is raised
  per query. With metadata filters, ``hnsw.iterative_scan`` (pgvector >= 0.8) keeps
  scanning until ``k`` filtered rows are found instead of post-filtering a fixed beam.
- Lexical search uses the ``|||`` match-disjunction operator: the user's question is
  *tokenised*, never parsed as Tantivy query syntax, so ``:``/``+``/``"`` are inert.
- Tenants: ``documents.doc_id`` and ``chunks.chunk_key`` hold storage ids, ``acme/pricing``
  and ``acme/pricing:c0000`` (bare in the default tenant), and both tables carry a
  ``tenant`` column that every read filters on. Rows are turned back into tenant-relative
  ids on the way out.

Concurrency between writes and space changes uses one advisory lock: writes hold it
shared, creating, activating and dropping spaces hold it exclusively. A write therefore
sees a fixed set of live spaces, and an activation's completeness check cannot race a
write that would leave a chunk without a vector.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Self

import numpy as np
import psycopg
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from hybrid_rag.domain.models import (
    Chunk,
    Document,
    EmbeddingSpace,
    Metadata,
    SpaceSpec,
    SpaceStatus,
    split_storage_id,
    storage_id,
)
from hybrid_rag.storage.base import (
    MAX_DIMS,
    SearchHit,
    SpaceError,
    SpacesChangedError,
    SpaceVectors,
    StoreError,
    index_type,
)
from hybrid_rag.text import word_tokens

SPACES_LOCK = 0x6872_6173  # "hras": shared by writes, exclusive for space changes
_TIE_MARGIN = 16  # extra BM25 rows fetched so equal scores at the cut-off sort by key

_COLS = (
    "chunk_key", "doc_id", "chunk_id", "ordinal", "doc_title", "text", "char_start", "char_end",
    "token_count", "section_path", "metadata", "tenant",
)  # fmt: skip
_SCORE = len(_COLS)  # searches select the score after the chunk columns
_CHUNK_COLS = ", ".join(_COLS)
_C_CHUNK_COLS = ", ".join(f"c.{col}" for col in _COLS)
_DOC_COLS = (
    "doc_id, title, source_uri, mime_type, content_sha256, ingest_fingerprint, metadata, "
    "created_at, updated_at, tenant"
)
_SPACE_COLS = (
    "id, model, dimensions, coalesce(document_prefix, ''), coalesce(query_prefix, ''), state, "
    "created_at, activated_at"
)


def index_name(space_id: int) -> str:
    return f"chunk_embeddings_hnsw_s{int(space_id)}"


def index_sql(space_id: int, dimensions: int, *, concurrently: bool) -> str:
    """The partial HNSW index of one space. Ids and sizes are ints, never user text."""
    sid, dims = int(space_id), int(dimensions)
    how = "CONCURRENTLY IF NOT EXISTS" if concurrently else "IF NOT EXISTS"
    kind = index_type(dims)
    return (
        f"CREATE INDEX {how} {index_name(sid)} ON chunk_embeddings "
        f"USING hnsw ((embedding::{kind}({dims})) {kind}_cosine_ops) "
        f"WITH (m = 16, ef_construction = 64) WHERE space_id = {sid}"
    )


def dense_sql(space_id: int, dimensions: int, *, filtered: bool) -> str:
    """Top-k in one space. Repeats the index expression and a literal space id, so the
    planner can match the space's partial HNSW index. Params: q (vector), k, t (tenant),
    f (filters)."""
    sid, dims = int(space_id), int(dimensions)
    where = " AND c.metadata @> %(f)s" if filtered else ""
    kind = index_type(dims)
    exact = f"e.embedding::vector({dims}) <=> %(q)s"
    indexed = exact if kind == "vector" else f"e.embedding::halfvec({dims}) <=> %(q)s::halfvec"
    return f"""
        SELECT * FROM (
            SELECT {_C_CHUNK_COLS}, 1 - ({exact}) AS score
            FROM chunk_embeddings e JOIN chunks c ON c.chunk_key = e.chunk_key
            WHERE e.space_id = {sid} AND c.tenant = %(t)s{where}
            ORDER BY {indexed}
            LIMIT %(k)s
        ) hits ORDER BY score DESC, chunk_key
    """


def lexical_sql(*, filtered: bool) -> str:
    """BM25 top rows. Ordered by the score alone, so pg_search can run a Top-K scan: with a
    tie-breaker in ORDER BY it cannot, and fetches every matching row instead, which with
    common words in a question is nearly the whole table (94 ms against 50 ms at 100k
    chunks). The caller fetches a few extra rows and breaks ties by key. Params: q, n, t
    (tenant), f."""
    where = " AND metadata @> %(f)s" if filtered else ""
    return f"""
        SELECT {_CHUNK_COLS}, pdb.score(chunk_key) AS score
        FROM chunks
        WHERE text ||| %(q)s AND tenant = %(t)s{where}
        ORDER BY score DESC
        LIMIT %(n)s
    """


def _chunk(row: Sequence[Any]) -> Chunk:
    return Chunk(
        doc_id=split_storage_id(row[1])[1],
        chunk_id=row[2],
        ordinal=row[3],
        doc_title=row[4],
        text=row[5],
        char_start=row[6],
        char_end=row[7],
        token_count=row[8],
        section_path=tuple(row[9]),
        metadata=row[10],
        tenant=row[11],
    )


def _document(row: Sequence[Any]) -> Document:
    return Document(
        doc_id=split_storage_id(row[0])[1],
        title=row[1],
        source_uri=row[2],
        mime_type=row[3],
        content_sha256=row[4].strip(),
        ingest_fingerprint=row[5],
        metadata=row[6],
        created_at=row[7],
        updated_at=row[8],
        tenant=row[9],
    )


def _space(row: Sequence[Any]) -> EmbeddingSpace:
    return EmbeddingSpace(
        space_id=row[0],
        model=row[1],
        dimensions=row[2],
        document_prefix=row[3],
        query_prefix=row[4],
        state=row[5],
        created_at=row[6],
        activated_at=row[7],
    )


def _vector(v: Sequence[float], dims: int) -> np.ndarray[Any, np.dtype[np.float32]]:
    vec = np.asarray(v, dtype=np.float32)
    if vec.shape != (dims,):
        raise StoreError(f"embedding has shape {vec.shape}, space expects ({dims},)")
    return vec


def _configure(parallel_workers: int | None) -> Callable[[AsyncConnection[Any]], Awaitable[None]]:
    async def configure(conn: AsyncConnection[Any]) -> None:
        await register_vector_async(conn)
        if parallel_workers is not None:
            # Many small concurrent searches: fanning each out to parallel workers multiplies
            # database CPU for latency that is hidden behind the query embedding anyway.
            await conn.execute(f"SET max_parallel_workers_per_gather = {int(parallel_workers)}")
            await conn.commit()

    return configure


class PostgresChunkStore:
    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool
        self._dims: dict[int, int] = {}  # space id -> dimensions; both never change

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        parallel_workers: int | None = 0,
    ) -> Self:
        """Open a pool. Run migrations first: type registration needs the vector extension."""
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            url,
            min_size=min_size,
            max_size=max_size,
            open=False,
            configure=_configure(parallel_workers),
        )
        await pool.open(wait=True, timeout=30.0)
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()

    # ------------------------------------------------------------------ writes ---

    async def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], vectors: SpaceVectors
    ) -> None:
        for c in chunks:
            if c.doc_id != document.doc_id or c.tenant != document.tenant:
                raise StoreError(f"chunk {c.storage_key} does not belong to {document.storage_id}")
        stored_id = document.storage_id
        rows = [
            (
                c.storage_key, stored_id, c.chunk_id, c.ordinal, c.doc_title, c.text,
                c.char_start, c.char_end, c.token_count, list(c.section_path), Jsonb(c.metadata),
                c.tenant,
            )
            for c in chunks
        ]  # fmt: skip
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("SELECT pg_advisory_xact_lock_shared(%s)", (SPACES_LOCK,))
            await cur.execute("SELECT id, dimensions FROM embedding_spaces")
            live = {int(r[0]): int(r[1]) for r in await cur.fetchall()}
            if not live:
                raise SpaceError("no embedding space yet: run `hybrid-rag db migrate`")
            if set(vectors) != set(live):
                raise SpacesChangedError(
                    f"vectors for spaces {sorted(vectors)}, live spaces {sorted(live)}"
                )
            vector_rows: list[tuple[int, str, Any]] = []
            for sid, vecs in vectors.items():
                if len(vecs) != len(chunks):
                    raise StoreError("chunks and embeddings must align")
                vector_rows.extend(
                    (sid, c.storage_key, _vector(v, live[sid]))
                    for c, v in zip(chunks, vecs, strict=True)
                )
            await cur.execute(
                f"""
                INSERT INTO documents ({_DOC_COLS})
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title, source_uri = EXCLUDED.source_uri,
                    mime_type = EXCLUDED.mime_type, content_sha256 = EXCLUDED.content_sha256,
                    ingest_fingerprint = EXCLUDED.ingest_fingerprint,
                    metadata = EXCLUDED.metadata, updated_at = EXCLUDED.updated_at
                """,
                (
                    stored_id, document.title, document.source_uri, document.mime_type,
                    document.content_sha256, document.ingest_fingerprint,
                    Jsonb(document.metadata), document.created_at, document.updated_at,
                    document.tenant,
                ),
            )  # fmt: skip
            # Vectors of the old chunks go with them (ON DELETE CASCADE).
            await cur.execute("DELETE FROM chunks WHERE doc_id = %s", (stored_id,))
            if rows:
                await cur.executemany(
                    f"INSERT INTO chunks ({_CHUNK_COLS}) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    rows,
                )
                await cur.executemany(
                    "INSERT INTO chunk_embeddings (space_id, chunk_key, embedding) "
                    "VALUES (%s, %s, %s)",
                    vector_rows,
                )

    async def set_fingerprint(self, doc_id: str, old: str, new: str, *, tenant: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE documents SET ingest_fingerprint = %s "
                "WHERE doc_id = %s AND tenant = %s AND ingest_fingerprint = %s",
                (new, storage_id(tenant, doc_id), tenant, old),
            )
            return bool(cur.rowcount > 0)

    async def delete_document(self, doc_id: str, *, tenant: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM documents WHERE doc_id = %s AND tenant = %s",
                (storage_id(tenant, doc_id), tenant),
            )
            return bool(cur.rowcount > 0)

    # ------------------------------------------------------------------- reads ---

    async def get_document(self, doc_id: str, *, tenant: str) -> Document | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE doc_id = %s AND tenant = %s",
                (storage_id(tenant, doc_id), tenant),
            )
            row = await cur.fetchone()
        return _document(row) if row else None

    async def count_chunks(self, doc_id: str | None = None, *, tenant: str | None = None) -> int:
        async with self._pool.connection() as conn:
            if doc_id is not None:
                if tenant is None:
                    raise StoreError("counting a document's chunks needs its tenant")
                cur = await conn.execute(
                    "SELECT count(*) FROM chunks WHERE doc_id = %s AND tenant = %s",
                    (storage_id(tenant, doc_id), tenant),
                )
            elif tenant is not None:
                cur = await conn.execute("SELECT count(*) FROM chunks WHERE tenant = %s", (tenant,))
            else:
                cur = await conn.execute("SELECT count(*) FROM chunks")
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def get_chunks(self, keys: Sequence[str], *, tenant: str) -> dict[str, Chunk]:
        if not keys:
            return {}
        stored = {}
        for key in keys:
            doc_id, _, chunk_id = key.rpartition(":")
            stored[f"{storage_id(tenant, doc_id)}:{chunk_id}"] = key
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks WHERE chunk_key = ANY(%s) AND tenant = %s",
                (list(stored), tenant),
            )
            rows = await cur.fetchall()
        return {stored[r[0]]: _chunk(r) for r in rows}

    async def sample_chunks(self, limit: int) -> list[Chunk]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks ORDER BY md5(chunk_key) LIMIT %s", (limit,)
            )
            rows = await cur.fetchall()
        return [_chunk(r) for r in rows]

    async def _space_dims(self, space_id: int) -> int:
        dims = self._dims.get(space_id)
        if dims is None:
            async with self._pool.connection() as conn:
                cur = await conn.execute(
                    "SELECT dimensions FROM embedding_spaces WHERE id = %s", (space_id,)
                )
                row = await cur.fetchone()
            if row is None:
                raise SpaceError(f"no embedding space {space_id}")
            dims = self._dims[space_id] = int(row[0])
        return dims

    async def dense_search(
        self,
        embedding: Sequence[float],
        k: int,
        filters: Metadata | None = None,
        *,
        space_id: int,
        tenant: str,
    ) -> list[SearchHit]:
        sid = int(space_id)
        dims = await self._space_dims(sid)
        q = np.asarray(embedding, dtype=np.float32)
        if q.shape != (dims,):
            raise StoreError(f"query embedding has shape {q.shape}, expected ({dims},)")
        if k <= 0:
            return []
        sql = dense_sql(sid, dims, filtered=bool(filters))
        params: dict[str, Any] = {"q": q, "k": k, "t": tenant, "f": Jsonb(filters or {})}
        async with self._pool.connection() as conn, conn.transaction():
            ef_search = max(40, min(1000, 2 * k))
            await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
            # The tenant is always a filter. While it lets every row through (one tenant)
            # an iterative scan costs nothing extra; when it does not, the scan keeps going
            # until k of the tenant's rows are found instead of returning fewer.
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [SearchHit(_chunk(r), float(r[_SCORE])) for r in rows]

    async def lexical_search(
        self, query: str, k: int, filters: Metadata | None = None, *, tenant: str
    ) -> list[SearchHit]:
        if k <= 0 or not word_tokens(query):
            return []
        sql = lexical_sql(filtered=bool(filters))
        params: dict[str, Any] = {
            "q": query, "n": k + _TIE_MARGIN, "t": tenant, "f": Jsonb(filters or {}),
        }  # fmt: skip
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        hits = sorted(
            (SearchHit(_chunk(r), float(r[_SCORE])) for r in rows),
            key=lambda h: (-h.score, h.chunk.key),
        )
        return hits[:k]

    # ------------------------------------------------------------- embedding spaces ---

    async def list_spaces(self) -> list[EmbeddingSpace]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(f"SELECT {_SPACE_COLS} FROM embedding_spaces ORDER BY id")
            spaces = [_space(r) for r in await cur.fetchall()]
        self._dims.update({s.space_id: s.dimensions for s in spaces})
        return spaces

    async def create_space(self, spec: SpaceSpec, *, active: bool = False) -> EmbeddingSpace:
        if spec.dimensions > MAX_DIMS:
            raise SpaceError(f"{spec.describe()} exceeds the HNSW limit of {MAX_DIMS} dims")
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (SPACES_LOCK,))
            cur = await conn.execute(f"SELECT {_SPACE_COLS} FROM embedding_spaces")
            existing = [_space(r) for r in await cur.fetchall()]
            if any(s.spec == spec for s in existing):
                raise SpaceError(f"a space for {spec.describe()} already exists")
            if active:
                if existing:
                    raise SpaceError("only the first space of a store can start active")
                cur = await conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)")
                row = await cur.fetchone()
                if row and row[0]:
                    raise SpaceError(
                        "a store with chunks needs a backfill before a space is active"
                    )
            cur = await conn.execute(
                "INSERT INTO embedding_spaces "
                "(model, dimensions, document_prefix, query_prefix, state, activated_at) "
                "VALUES (%s, %s, %s, %s, %s, CASE WHEN %s THEN now() END) "
                f"RETURNING {_SPACE_COLS}",
                (
                    spec.model, spec.dimensions, spec.document_prefix, spec.query_prefix,
                    "active" if active else "building", active,
                ),
            )  # fmt: skip
            row = await cur.fetchone()
            assert row is not None
            created = _space(row)
            if active:  # the store is empty, so building the index now costs nothing
                await conn.execute(
                    index_sql(created.space_id, created.dimensions, concurrently=False).encode()
                )
        self._dims[created.space_id] = created.dimensions
        return created

    async def _get_space(self, conn: AsyncConnection[Any], space_id: int) -> EmbeddingSpace:
        cur = await conn.execute(
            f"SELECT {_SPACE_COLS} FROM embedding_spaces WHERE id = %s", (space_id,)
        )
        row = await cur.fetchone()
        if row is None:
            raise SpaceError(f"no embedding space {space_id}")
        return _space(row)

    async def _missing(self, conn: AsyncConnection[Any], space_id: int) -> int:
        cur = await conn.execute(
            "SELECT count(*) FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_embeddings e "
            "WHERE e.space_id = %s AND e.chunk_key = c.chunk_key)",
            (space_id,),
        )
        row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def _index_valid(self, conn: AsyncConnection[Any], space_id: int) -> bool | None:
        """True: valid. False: exists but invalid (a failed concurrent build). None: absent."""
        cur = await conn.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = %s",
            (index_name(space_id),),
        )
        row = await cur.fetchone()
        return None if row is None else bool(row[0])

    async def space_status(self, space_id: int) -> SpaceStatus:
        async with self._pool.connection() as conn:
            space = await self._get_space(conn, space_id)
            cur = await conn.execute("SELECT count(*) FROM chunks")
            row = await cur.fetchone()
            chunks = int(row[0]) if row else 0
            missing = await self._missing(conn, space_id)
            valid = await self._index_valid(conn, space_id)
        return SpaceStatus(space=space, chunks=chunks, missing=missing, index_ready=bool(valid))

    async def chunks_missing_vectors(self, space_id: int, limit: int) -> list[Chunk]:
        async with self._pool.connection() as conn:
            await self._get_space(conn, space_id)
            cur = await conn.execute(
                f"SELECT {_C_CHUNK_COLS} FROM chunks c WHERE NOT EXISTS ("
                "SELECT 1 FROM chunk_embeddings e WHERE e.space_id = %s "
                "AND e.chunk_key = c.chunk_key) ORDER BY c.chunk_key LIMIT %s",
                (space_id, limit),
            )
            rows = await cur.fetchall()
        return [_chunk(r) for r in rows]

    async def put_vectors(self, space_id: int, vectors: Mapping[str, Sequence[float]]) -> int:
        dims = await self._space_dims(space_id)
        rows = [(space_id, key, _vector(v, dims), key) for key, v in vectors.items()]
        for attempt in (1, 2):
            try:
                return await self._put_vectors(space_id, rows)
            except psycopg.errors.ForeignKeyViolation:
                # A chunk was deleted between the existence check and the insert. The
                # retry's check no longer sees it.
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def _put_vectors(self, space_id: int, rows: list[tuple[Any, ...]]) -> int:
        added = 0
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("SELECT pg_advisory_xact_lock_shared(%s)", (SPACES_LOCK,))
            await self._get_space(conn, space_id)
            for row in rows:
                # Only chunks that still exist and still lack a vector: a write since the
                # backfill read this chunk carries a fresher vector, which must win.
                await cur.execute(
                    "INSERT INTO chunk_embeddings (space_id, chunk_key, embedding) "
                    "SELECT %s, %s, %s WHERE EXISTS (SELECT 1 FROM chunks WHERE chunk_key = %s) "
                    "ON CONFLICT (space_id, chunk_key) DO NOTHING",
                    row,
                )
                added += max(cur.rowcount, 0)
        return added

    async def build_index(self, space_id: int) -> None:
        dims = await self._space_dims(space_id)
        async with self._pool.connection() as conn:
            await conn.set_autocommit(True)  # CONCURRENTLY cannot run in a transaction
            try:
                if await self._index_valid(conn, space_id) is False:
                    # A failed concurrent build leaves an invalid index behind; start over.
                    await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {index_name(space_id)}")
                await conn.execute(index_sql(space_id, dims, concurrently=True).encode())
            finally:
                await conn.set_autocommit(False)

    async def activate_space(self, space_id: int) -> EmbeddingSpace:
        async with self._pool.connection() as conn, conn.transaction():
            # Exclusive: waits for in-flight writes, so the completeness check below cannot
            # miss a chunk that one of them is about to commit without this space's vector.
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (SPACES_LOCK,))
            target = await self._get_space(conn, space_id)
            if target.state == "active":
                return target
            missing = await self._missing(conn, space_id)
            if missing:
                raise SpaceError(f"space {space_id} lacks vectors for {missing} chunks")
            if not await self._index_valid(conn, space_id):
                raise SpaceError(f"space {space_id} has no valid index; build it first")
            await conn.execute(
                "UPDATE embedding_spaces SET state = 'standby' WHERE state = 'active'"
            )
            await conn.execute(
                "UPDATE embedding_spaces SET state = 'active', activated_at = now() WHERE id = %s",
                (space_id,),
            )
            return await self._get_space(conn, space_id)

    async def drop_space(self, space_id: int) -> None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(%s)", (SPACES_LOCK,))
                target = await self._get_space(conn, space_id)
                if target.state == "active":
                    raise SpaceError("the active space cannot be dropped; activate another first")
                # Its vectors go with it (ON DELETE CASCADE).
                await conn.execute("DELETE FROM embedding_spaces WHERE id = %s", (space_id,))
            await conn.set_autocommit(True)
            try:
                await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {index_name(space_id)}")
            finally:
                await conn.set_autocommit(False)
        self._dims.pop(space_id, None)
