import json
from datetime import UTC, datetime

import pytest

from hybrid_rag.api.container import static_records
from hybrid_rag.auth.keys import (
    ApiKeyRecord,
    generate_key,
    hash_key,
    matches,
    prefix_of,
)
from hybrid_rag.auth.ratelimit import TokenBucketLimiter
from hybrid_rag.auth.store import InMemoryKeyStore, KeyStoreError
from hybrid_rag.config import Settings


def test_generated_keys_are_hashed_and_recognisable() -> None:
    new = generate_key("ci", ("query", "ingest", "query"))
    assert new.key.startswith("hrag_") and len(new.key) == 57
    assert prefix_of(new.key) == new.record.prefix
    assert new.record.key_sha256 == hash_key(new.key) != new.key
    assert new.key not in new.record.model_dump_json()  # the record never holds the key
    assert new.record.scopes == ("query", "ingest")  # duplicates dropped, order kept
    assert matches(new.key, new.record)
    assert not matches(new.key[:-1] + ("A" if new.key[-1] != "A" else "B"), new.record)
    assert generate_key("ci", ("query",)).key != new.key


@pytest.mark.parametrize(
    "token",
    ["", "hrag_", "hrag_1234567_" + "a" * 43, "hrag_GGGGGGGG_" + "a" * 43, "sk-" + "a" * 50],
)
def test_malformed_keys_have_no_prefix(token: str) -> None:
    assert prefix_of(token) is None


def test_admin_implies_every_scope() -> None:
    admin = generate_key("ops", ("admin",)).record
    reader = generate_key("app", ("query",)).record
    assert admin.allows("query") and admin.allows("ingest")
    assert reader.allows("query") and not reader.allows("ingest")


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


async def test_token_bucket_bursts_then_refills() -> None:
    clock = Clock()
    limiter = TokenBucketLimiter(burst=3, clock=clock)
    decisions = [await limiter.check("k", per_minute=60) for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert [d.remaining for d in decisions[:3]] == [2, 1, 0]
    assert decisions[3].retry_after_s == 1  # one token per second at 60/min
    clock.t += 1.0
    assert (await limiter.check("k", per_minute=60)).allowed
    assert (await limiter.check("other", per_minute=60)).allowed  # buckets are per key


async def test_slow_keys_get_a_smaller_burst_and_longer_wait() -> None:
    limiter = TokenBucketLimiter(burst=20, clock=Clock())
    first, second = [await limiter.check("slow", per_minute=1) for _ in range(2)]
    assert first.allowed and not second.allowed
    assert second.retry_after_s == 60
    with pytest.raises(ValueError, match="burst"):
        TokenBucketLimiter(burst=0)


async def test_full_buckets_are_dropped_when_there_are_too_many() -> None:
    clock = Clock()
    limiter = TokenBucketLimiter(burst=5, clock=clock, max_buckets=3)
    for caller in ("a", "b", "c", "d"):
        await limiter.check(caller, per_minute=60)
    assert limiter.tracked == 4  # none had refilled, so none could go
    clock.t += 1.0  # one token per second: every bucket is full again
    for _ in range(5):
        await limiter.check("a", per_minute=60)  # a empties its bucket
    await limiter.check("e", per_minute=60)
    assert limiter.tracked == 2  # the full buckets went; a's did not
    assert not (await limiter.check("a", per_minute=60)).allowed  # so a is still limited


def test_the_caller_address_comes_from_a_trusted_header_only() -> None:
    from starlette.requests import Request

    from hybrid_rag.api.security import client_address

    def request(headers: dict[str, str]) -> Request:
        raw = [(k.encode(), v.encode()) for k, v in headers.items()]
        return Request({"type": "http", "headers": raw, "client": ("192.0.2.5", 4000)})

    spoofed = request({"x-real-ip": "203.0.113.1"})
    assert client_address(spoofed, None) == "192.0.2.5"  # no header trusted: the socket
    assert client_address(spoofed, "x-real-ip") == "203.0.113.1"
    listed = request({"x-forwarded-for": " 203.0.113.9 , 10.0.0.1"})
    assert client_address(listed, "x-forwarded-for") == "203.0.113.9"
    assert client_address(request({}), "x-real-ip") == "192.0.2.5"  # header missing


async def test_memory_key_store_lifecycle() -> None:
    a, b = generate_key("a", ("query",)).record, generate_key("b", ("ingest",)).record
    store = InMemoryKeyStore([a])
    await store.create(b)
    assert [r.name for r in await store.list()] == ["a", "b"]
    assert (await store.get_by_prefix(b.prefix)) is not None
    with pytest.raises(KeyStoreError, match="duplicate"):
        await store.create(b)
    revoked = await store.revoke(a.prefix)
    assert revoked is not None and revoked.revoked_at is not None
    again = await store.revoke(a.key_id)
    assert again is not None and again.revoked_at == revoked.revoked_at  # idempotent
    assert await store.revoke("nope") is None
    at = datetime(2026, 1, 1, tzinfo=UTC)
    await store.touch(b.key_id, at)
    touched = await store.get_by_prefix(b.prefix)
    assert touched is not None and touched.last_used_at == at


def test_static_keys_come_from_settings_json(monkeypatch: pytest.MonkeyPatch) -> None:
    new = generate_key("edge", ("query",))
    entry = {
        "name": "edge",
        "prefix": new.record.prefix,
        "key_sha256": new.record.key_sha256,
        "scopes": ["query"],
        "rate_limit_per_minute": 5,
    }
    monkeypatch.setenv("HRAG_AUTH__ENABLED", "true")
    monkeypatch.setenv("HRAG_AUTH__STATIC_KEYS", json.dumps([entry]))
    settings = Settings()
    [record] = static_records(settings.auth)
    assert isinstance(record, ApiKeyRecord)
    assert (record.name, record.prefix, record.rate_limit_per_minute) == (
        "edge",
        entry["prefix"],
        5,
    )
    assert matches(new.key, record)
