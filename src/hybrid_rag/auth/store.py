"""Where API key records live: Postgres in production, memory for tests and single nodes.

Static keys from settings (``HRAG_AUTH__STATIC_KEYS``, hashes only) are served by both, so a
deployment without a database can still require keys.
"""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from hybrid_rag.auth.keys import ApiKeyRecord


class KeyStoreError(RuntimeError):
    pass


class KeyStore(Protocol):
    async def get_by_prefix(self, prefix: str) -> ApiKeyRecord | None: ...

    async def create(self, record: ApiKeyRecord) -> None: ...

    async def list(self) -> list[ApiKeyRecord]: ...

    async def revoke(self, key_id_or_prefix: str) -> ApiKeyRecord | None: ...

    async def touch(self, key_id: str, at: datetime) -> None: ...

    async def close(self) -> None: ...


def _now() -> datetime:
    return datetime.now(UTC)


class InMemoryKeyStore:
    def __init__(self, records: Iterable[ApiKeyRecord] = ()) -> None:
        self._by_prefix: dict[str, ApiKeyRecord] = {}
        for r in records:
            self._add(r)

    def _add(self, record: ApiKeyRecord) -> None:
        if record.prefix in self._by_prefix:
            raise KeyStoreError(f"duplicate key prefix {record.prefix!r}")
        self._by_prefix[record.prefix] = record

    async def get_by_prefix(self, prefix: str) -> ApiKeyRecord | None:
        return self._by_prefix.get(prefix)

    async def create(self, record: ApiKeyRecord) -> None:
        self._add(record.model_copy(update={"created_at": record.created_at or _now()}))

    async def list(self) -> list[ApiKeyRecord]:
        return sorted(self._by_prefix.values(), key=lambda r: (r.name, r.key_id))

    async def revoke(self, key_id_or_prefix: str) -> ApiKeyRecord | None:
        for prefix, r in self._by_prefix.items():
            if key_id_or_prefix in (r.key_id, r.prefix):
                revoked = r.model_copy(update={"revoked_at": r.revoked_at or _now()})
                self._by_prefix[prefix] = revoked
                return revoked
        return None

    async def touch(self, key_id: str, at: datetime) -> None:
        for prefix, r in self._by_prefix.items():
            if r.key_id == key_id:
                self._by_prefix[prefix] = r.model_copy(update={"last_used_at": at})

    async def close(self) -> None:
        return None


_COLUMNS = (
    "key_id, name, prefix, key_sha256, scopes, rate_limit_per_minute, created_at, "
    "last_used_at, revoked_at, tenant"
)


def _record(row: Sequence[Any]) -> ApiKeyRecord:
    return ApiKeyRecord(
        key_id=row[0],
        name=row[1],
        prefix=row[2],
        key_sha256=row[3],
        scopes=tuple(row[4]),
        rate_limit_per_minute=row[5],
        created_at=row[6],
        last_used_at=row[7],
        revoked_at=row[8],
        tenant=row[9],
    )


class PostgresKeyStore:
    """``api_keys`` table (migration 0003). Static keys answer lookups first."""

    def __init__(self, pool: Any, static: InMemoryKeyStore | None = None) -> None:
        self._pool = pool
        self._static = static or InMemoryKeyStore()

    @classmethod
    async def connect(
        cls, url: str, static: Iterable[ApiKeyRecord] = (), *, max_size: int = 4
    ) -> "PostgresKeyStore":
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(url, min_size=1, max_size=max_size, open=False)
        await pool.open(wait=True)
        return cls(pool, InMemoryKeyStore(static))

    async def get_by_prefix(self, prefix: str) -> ApiKeyRecord | None:
        if (hit := await self._static.get_by_prefix(prefix)) is not None:
            return hit
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_COLUMNS} FROM api_keys WHERE prefix = %s", (prefix,)
            )
            row = await cur.fetchone()
        return _record(row) if row else None

    async def create(self, record: ApiKeyRecord) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO api_keys (key_id, name, prefix, key_sha256, scopes, "
                "rate_limit_per_minute, tenant) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    record.key_id,
                    record.name,
                    record.prefix,
                    record.key_sha256,
                    list(record.scopes),
                    record.rate_limit_per_minute,
                    record.tenant,
                ),
            )

    async def list(self) -> list[ApiKeyRecord]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(f"SELECT {_COLUMNS} FROM api_keys ORDER BY name, key_id")
            rows = await cur.fetchall()
        return [*await self._static.list(), *(_record(r) for r in rows)]

    async def revoke(self, key_id_or_prefix: str) -> ApiKeyRecord | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"UPDATE api_keys SET revoked_at = COALESCE(revoked_at, now()) "
                f"WHERE key_id = %s OR prefix = %s RETURNING {_COLUMNS}",
                (key_id_or_prefix, key_id_or_prefix),
            )
            row = await cur.fetchone()
        return _record(row) if row else None

    async def touch(self, key_id: str, at: datetime) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE api_keys SET last_used_at = %s WHERE key_id = %s", (at, key_id)
            )

    async def close(self) -> None:
        await self._pool.close()
