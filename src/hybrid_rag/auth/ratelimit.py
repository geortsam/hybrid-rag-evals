"""Per-key token-bucket rate limiting.

Each key has a bucket of ``burst`` tokens that refills continuously at
``requests_per_minute / 60`` tokens per second; a request takes one token. Buckets live in
process memory, so with N API replicas a key gets up to N times its limit. That is the
usual trade-off for a limiter without shared state; put a shared implementation (Redis,
Postgres) behind :class:`RateLimiter` when exact cluster-wide limits matter.

A bucket that has refilled is the same as no bucket, so once there are more than
``max_buckets``, full ones are dropped: callers without a key are limited per address, and
addresses are unbounded.
"""

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    limit: int  # requests per minute for this key
    remaining: int  # whole tokens left after this request
    retry_after_s: int  # 0 when allowed; otherwise seconds until one token is available


class RateLimiter(Protocol):
    async def check(self, key_id: str, per_minute: int) -> Decision: ...


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float
    full_at: float  # when it will have refilled, if left alone


class TokenBucketLimiter:
    def __init__(
        self,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
        max_buckets: int = 10_000,
    ) -> None:
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self._burst = burst
        self._clock = clock
        self._max_buckets = max_buckets
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    @property
    def tracked(self) -> int:
        """How many buckets are held (not ``__len__``: an empty limiter must stay truthy)."""
        return len(self._buckets)

    async def check(self, key_id: str, per_minute: int) -> Decision:
        rate = per_minute / 60.0
        capacity = float(min(self._burst, per_minute))
        async with self._lock:
            now = self._clock()
            bucket = self._buckets.get(key_id)
            if bucket is None:
                if len(self._buckets) >= self._max_buckets:
                    self._drop_full(now)
                bucket = self._buckets[key_id] = _Bucket(capacity, now, now)
            bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated) * rate)
            bucket.updated = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                decision = Decision(True, per_minute, int(bucket.tokens), 0)
            else:
                wait = (1.0 - bucket.tokens) / rate
                decision = Decision(False, per_minute, 0, max(1, math.ceil(wait)))
            bucket.full_at = now + (capacity - bucket.tokens) / rate
            return decision

    def _drop_full(self, now: float) -> None:
        for key_id in [k for k, b in self._buckets.items() if b.full_at <= now]:
            del self._buckets[key_id]
