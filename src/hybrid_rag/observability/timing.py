"""Per-request trace recorder: stage timings and model usage, threaded through the pipeline."""

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from hybrid_rag.domain.models import Stage, StageTiming, TokenUsage


class TraceRecorder:
    def __init__(
        self, request_id: str | None = None, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.request_id = request_id or uuid.uuid4().hex
        self._clock = clock
        self._t0 = clock()
        self.timings: list[StageTiming] = []
        self.usage: list[TokenUsage] = []

    @contextmanager
    def stage(self, stage: Stage) -> Iterator[None]:
        """Time a stage. Recorded even if it raises, so failed stages show their cost."""
        start = self._clock()
        try:
            yield
        finally:
            self.timings.append(
                StageTiming(stage=stage, duration_ms=(self._clock() - start) * 1000.0)
            )

    def add_usage(self, usage: TokenUsage) -> None:
        self.usage.append(usage)

    def elapsed_ms(self) -> float:
        return (self._clock() - self._t0) * 1000.0
