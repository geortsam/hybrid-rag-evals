"""Minimal, safe SQL migration runner.

- Ordered ``NNNN_name.sql`` files, each applied in its own transaction.
- Checksums of applied files are verified: editing a shipped migration is an error.
- A session advisory lock makes concurrent ``migrate`` runs (e.g. N replicas) safe.
- A fresh database gets its first embedding space from the settings. Afterwards the
  settings must name a live space: a different model is switched to with
  ``hybrid-rag embeddings``, never by editing settings, so vectors are never mixed.
"""

import hashlib
from pathlib import Path
from typing import Any

import psycopg

from hybrid_rag.domain.models import SpaceSpec
from hybrid_rag.storage.base import MAX_DIMS, VECTOR_INDEX_MAX_DIMS
from hybrid_rag.storage.postgres import index_sql

_LOCK_ID = 0x6872_6167  # "hrag"


class MigrationError(RuntimeError):
    pass


async def migrate(
    url: str,
    migrations_dir: Path,
    *,
    embedding_model: str,
    embedding_dim: int,
    document_prefix: str = "",
    query_prefix: str = "",
) -> list[str]:
    """Apply pending migrations. Returns the versions applied by this call."""
    if embedding_dim > MAX_DIMS:
        raise MigrationError(
            f"embedding dim {embedding_dim} exceeds pgvector's HNSW limit ({MAX_DIMS}, as "
            "halfvec); use a smaller or Matryoshka-truncated model"
        )
    spec = SpaceSpec(
        model=embedding_model,
        dimensions=embedding_dim,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )
    migrations = _load(migrations_dir)

    applied_now: list[str] = []
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_ID,))
        try:
            await conn.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                       version text PRIMARY KEY,
                       checksum text NOT NULL,
                       applied_at timestamptz NOT NULL DEFAULT now())"""
            )
            cur = await conn.execute("SELECT version, checksum FROM schema_migrations")
            applied = {v: c for v, c in await cur.fetchall()}
            for version, template in migrations:
                checksum = hashlib.sha256(template.encode()).hexdigest()
                if version in applied:
                    if applied[version] != checksum:
                        raise MigrationError(f"{version}.sql was modified after being applied")
                    continue
                # Only 0001 uses it, for a column and index that 0005 replaces by one index
                # per space (halfvec above 2,000 dims). On a new database that column never
                # holds a row, so a larger model fits by sizing it at the vector limit.
                sql = template.replace(
                    "{embedding_dim}", str(min(embedding_dim, VECTOR_INDEX_MAX_DIMS))
                )
                async with conn.transaction():
                    await conn.execute(sql.encode())
                    await conn.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                        (version, checksum),
                    )
                applied_now.append(version)
            multi_space = any(v == "0005_embedding_spaces" for v, _ in migrations)
            async with conn.transaction():
                await _pin_embedding_space(conn, spec, multi_space=multi_space)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_ID,))
    return applied_now


def _load(migrations_dir: Path) -> list[tuple[str, str]]:
    files = sorted(migrations_dir.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    if not files:
        raise MigrationError(f"no migrations found in {migrations_dir}")
    return [(f.stem, f.read_text(encoding="utf-8")) for f in files]


async def _pin_embedding_space(
    conn: psycopg.AsyncConnection[Any], spec: SpaceSpec, *, multi_space: bool
) -> None:
    if not multi_space:  # a database stopped before 0005 (tests of older upgrades)
        await _pin_single(conn, spec)
        return
    # A space from before 0005 has no recorded prefixes: they are the ones it was embedded
    # with, which the settings still name (the model and size were pinned until now).
    await conn.execute(
        "UPDATE embedding_spaces SET document_prefix = %s, query_prefix = %s "
        "WHERE document_prefix IS NULL AND model = %s AND dimensions = %s",
        (spec.document_prefix, spec.query_prefix, spec.model, spec.dimensions),
    )
    cur = await conn.execute(
        "SELECT id, model, dimensions, coalesce(document_prefix, ''), coalesce(query_prefix, ''), "
        "state FROM embedding_spaces ORDER BY id"
    )
    rows = await cur.fetchall()
    if not rows:
        cur = await conn.execute(
            "INSERT INTO embedding_spaces "
            "(model, dimensions, document_prefix, query_prefix, state, activated_at) "
            "VALUES (%s, %s, %s, %s, 'active', now()) RETURNING id",
            (spec.model, spec.dimensions, spec.document_prefix, spec.query_prefix),
        )
        row = await cur.fetchone()
        assert row is not None
        await conn.execute(index_sql(int(row[0]), spec.dimensions, concurrently=False).encode())
        return
    live = [
        (SpaceSpec(model=r[1], dimensions=r[2], document_prefix=r[3], query_prefix=r[4]), r)
        for r in rows
    ]
    if not any(s == spec for s, _ in live):
        described = "; ".join(f"space {r[0]}: {s.describe()}, {r[5]}" for s, r in live)
        raise MigrationError(
            f"settings specify {spec.describe()}, but the database's embedding spaces are "
            f"{described}. Point HRAG_EMBEDDING__* at a live space, or switch models with "
            "`hybrid-rag embeddings create` (see the README)"
        )


async def _pin_single(conn: psycopg.AsyncConnection[Any], spec: SpaceSpec) -> None:
    cur = await conn.execute("SELECT model, dimensions FROM embedding_spaces WHERE id = 1")
    row = await cur.fetchone()
    if row is None:
        await conn.execute(
            "INSERT INTO embedding_spaces (id, model, dimensions) VALUES (1, %s, %s)",
            (spec.model, spec.dimensions),
        )
        return
    db_model, db_dim = str(row[0]), int(row[1])
    if (db_model, db_dim) != (spec.model, spec.dimensions):
        raise MigrationError(
            f"database is indexed with {db_model!r} (dim {db_dim}) but settings specify "
            f"{spec.model!r} (dim {spec.dimensions})"
        )
