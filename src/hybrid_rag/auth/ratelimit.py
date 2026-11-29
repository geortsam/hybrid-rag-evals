"""Per-key token-bucket rate limiting.

Each key has a bucket of ``burst`` tokens that refills continuously at
``requests_per_minute / 60`` tokens per second; a request takes one token. Buckets live in
process memory, so with N API replicas a key gets up to N times its limit. That is the
usual trade-off for a limiter without shared state; put a shared implementation (Redis,
Postgres) behind :class:`RateLimiter` when exact cluster-wide limits matter.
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


class TokenBucketLimiter:
    def __init__(self, burst: int, clock: Callable[[], float] = time.monotonic) -> None:
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self._burst = burst
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def check(self, key_id: str, per_minute: int) -> Decision:
        rate = per_minute / 60.0
        capacity = float(min(self._burst, per_minute))
        async with self._lock:
            now = self._clock()
            bucket = self._buckets.get(key_id)
            if bucket is None:
                bucket = self._buckets[key_id] = _Bucket(tokens=capacity, updated=now)
            bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated) * rate)
            bucket.updated = now
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return Decision(True, per_minute, int(bucket.tokens), 0)
            wait = (1.0 - bucket.tokens) / rate
            return Decision(False, per_minute, 0, max(1, math.ceil(wait)))
