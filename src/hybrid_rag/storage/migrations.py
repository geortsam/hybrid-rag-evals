"""Minimal, safe SQL migration runner.

- Ordered ``NNNN_name.sql`` files, each applied in its own transaction.
- Checksums of applied files are verified: editing a shipped migration is an error.
- A session advisory lock makes concurrent ``migrate`` runs (e.g. N replicas) safe.
- The active embedding space (model, dimension) is pinned; changing it demands a re-index
  instead of silently mixing incompatible vectors.
"""

import hashlib
from pathlib import Path

import psycopg

_LOCK_ID = 0x6872_6167  # "hrag"
HNSW_MAX_DIMS = 2000  # pgvector HNSW limit for `vector`; larger models need halfvec


class MigrationError(RuntimeError):
    pass


async def migrate(
    url: str, migrations_dir: Path, *, embedding_model: str, embedding_dim: int
) -> list[str]:
    """Apply pending migrations. Returns the versions applied by this call."""
    if embedding_dim > HNSW_MAX_DIMS:
        raise MigrationError(
            f"embedding dim {embedding_dim} exceeds pgvector HNSW limit ({HNSW_MAX_DIMS}); "
            "use a smaller/Matryoshka-truncated model or switch the column to halfvec"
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
                sql = template.replace("{embedding_dim}", str(embedding_dim))
                async with conn.transaction():
                    await conn.execute(sql.encode())
                    await conn.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                        (version, checksum),
                    )
                applied_now.append(version)
            await _pin_embedding_space(conn, embedding_model, embedding_dim)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_ID,))
    return applied_now


def _load(migrations_dir: Path) -> list[tuple[str, str]]:
    files = sorted(migrations_dir.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    if not files:
        raise MigrationError(f"no migrations found in {migrations_dir}")
    return [(f.stem, f.read_text(encoding="utf-8")) for f in files]


async def _pin_embedding_space(conn: psycopg.AsyncConnection[object], model: str, dim: int) -> None:
    cur = await conn.execute("SELECT model, dimensions FROM embedding_spaces WHERE id = 1")
    row = await cur.fetchone()
    if row is None:
        await conn.execute(
            "INSERT INTO embedding_spaces (id, model, dimensions) VALUES (1, %s, %s)", (model, dim)
        )
        return
    db_model, db_dim = str(row[0]), int(row[1])  # type: ignore[index]
    if (db_model, db_dim) != (model, dim):
        raise MigrationError(
            f"database is indexed with {db_model!r} (dim {db_dim}) but settings specify "
            f"{model!r} (dim {dim}); re-index into a fresh database or restore the settings"
        )
