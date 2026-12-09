"""API key format, hashing and the records kept for each key.

A key looks like ``hrag_1a2b3c4d_<43 url-safe characters>``. The 8-hex-digit prefix is a
public lookup handle (it appears in logs and ``keys list``); the rest is a 256-bit secret.
Only a SHA-256 of the whole key is stored. A slow password hash buys nothing here: the
secret is random and 256 bits long, so there is nothing to brute-force, and a fast hash
keeps per-request verification cheap. Comparison is constant-time.
"""

import hashlib
import hmac
import re
import secrets
import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from hybrid_rag.domain.models import DEFAULT_TENANT, TenantId

Scope = Literal["query", "ingest", "admin"]
SCOPES: tuple[Scope, ...] = ("query", "ingest", "admin")
KEY_PREFIX = "hrag_"
_KEY = re.compile(r"^hrag_(?P<prefix>[0-9a-f]{8})_[A-Za-z0-9_-]{43}$")

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ApiKeyRecord(BaseModel):
    """What the server stores about a key. Never contains the key itself."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: str
    name: str = Field(min_length=1, max_length=128)
    prefix: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{8}$")]
    key_sha256: Sha256Hex
    scopes: tuple[Scope, ...] = Field(min_length=1)
    rate_limit_per_minute: int | None = Field(
        default=None, ge=1, description="Overrides the server default for this key."
    )
    tenant: TenantId = Field(
        default=DEFAULT_TENANT,
        description="The only tenant whose documents and jobs this key can see or change.",
    )
    created_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None

    def allows(self, scope: Scope) -> bool:
        return "admin" in self.scopes or scope in self.scopes


class NewKey(BaseModel):
    """A freshly generated key: the plaintext exists only here, once."""

    model_config = ConfigDict(frozen=True)

    key: str
    record: ApiKeyRecord


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def prefix_of(key: str) -> str | None:
    """The lookup prefix of a well-formed key, or None for anything else."""
    m = _KEY.fullmatch(key)
    return m["prefix"] if m else None


def matches(key: str, record: ApiKeyRecord) -> bool:
    return hmac.compare_digest(hash_key(key), record.key_sha256)


def generate_key(
    name: str,
    scopes: tuple[Scope, ...],
    *,
    rate_limit_per_minute: int | None = None,
    tenant: str = DEFAULT_TENANT,
    now: datetime | None = None,
) -> NewKey:
    prefix = secrets.token_hex(4)
    secret = secrets.token_urlsafe(32)  # 43 characters, 256 bits
    key = f"{KEY_PREFIX}{prefix}_{secret}"
    record = ApiKeyRecord(
        key_id=uuid.uuid4().hex,
        name=name,
        prefix=prefix,
        key_sha256=hash_key(key),
        scopes=tuple(dict.fromkeys(scopes)),
        rate_limit_per_minute=rate_limit_per_minute,
        tenant=tenant,
        created_at=now,
    )
    return NewKey(key=key, record=record)
