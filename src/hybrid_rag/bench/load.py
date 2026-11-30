"""Open-loop load generator for the HTTP API (``hybrid-rag bench load``).

Requests arrive at a fixed average rate (Poisson arrivals), whether or not earlier ones have
finished, and each request's latency is measured from its *scheduled* send time. A closed
loop (N clients, each waiting for its answer) slows down when the server does, so it hides
queueing: the classic "coordinated omission" mistake. Here a slow server shows up as latency.

The rate goes up in steps until the server saturates (errors, or p95 past a limit), giving
the curve that capacity planning needs: how much traffic one process takes before latency
bends. With ``max_cost_usd`` the run stops before the money the responses report adds up to
the cap, counting requests still in flight at the costliest price seen so far.
"""

import asyncio
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from hybrid_rag.evals.metrics import percentile

Endpoint = Literal["query", "stream"]


class Percentiles(BaseModel):
    p50: float
    p95: float
    p99: float
    max: float

    @classmethod
    def of(cls, values: Sequence[float]) -> "Percentiles | None":
        if not values:
            return None
        return cls(
            p50=round(percentile(values, 50), 1),
            p95=round(percentile(values, 95), 1),
            p99=round(percentile(values, 99), 1),
            max=round(max(values), 1),
        )


class StepReport(BaseModel):
    offered_rps: float
    requests: int = Field(description="Requests sent.")
    ok: int
    errors: dict[str, int] = Field(description="By HTTP status or failure kind.")
    skipped_for_budget: int = 0
    wall_s: float = Field(description="From the first scheduled send to the last response.")
    throughput_rps: float = Field(description="Successful responses per second of wall time.")
    latency_ms: Percentiles | None = Field(description="Client-side, from scheduled send time.")
    server_ms: Percentiles | None = Field(description="The server's own total (trace.total_ms).")
    answered_ms: Percentiles | None = Field(
        default=None,
        description="Client-side latency of answers only (not abstentions), comparable with "
        "first_sentence_ms.",
    )
    stage_p50_ms: dict[str, float]
    stage_p95_ms: dict[str, float]
    first_sentence_ms: Percentiles | None = Field(
        default=None,
        description="Streaming only: first verified sentence, from scheduled send. Covers "
        "answers that streamed one, so abstentions (fast, no sentence) are not in it.",
    )
    abstained: int
    max_send_lag_ms: float = Field(
        description="How late the generator fired. Large values mean the client fell behind."
    )
    cost_usd: float


class LoadReport(BaseModel):
    run_id: str
    label: str
    started_at: datetime
    git_sha: str | None
    target: str
    endpoint: Endpoint
    server: dict[str, Any] = Field(description="/readyz at the start of the run.")
    questions: int
    seed: int
    steps: list[StepReport]
    stopped: str | None = Field(description="Why the run ended early, if it did.")
    cost_usd: float
    budget_usd: float | None


@dataclass(slots=True)
class _Result:
    status: str
    latency_ms: float = 0.0
    send_lag_ms: float = 0.0
    server_ms: float | None = None
    stages: dict[str, float] = field(default_factory=dict)
    first_sentence_ms: float | None = None
    abstained: bool | None = None
    cost_usd: float = 0.0


class Budget:
    """Admits a request only if, even at the costliest price seen so far, every request in
    flight plus this one stays within the cap."""

    def __init__(self, cap_usd: float | None, estimate_usd: float) -> None:
        self.cap = cap_usd
        self.spent = 0.0
        self.in_flight = 0
        self.per_request = estimate_usd

    def admit(self) -> bool:
        if self.cap is not None:
            projected = self.spent + (self.in_flight + 1) * self.per_request
            if projected > self.cap:
                return False
        self.in_flight += 1
        return True

    def settle(self, cost_usd: float) -> None:
        self.in_flight -= 1
        self.spent += cost_usd
        self.per_request = max(self.per_request, cost_usd)


def poisson_offsets(rate_rps: float, n: int, rng: random.Random) -> list[float]:
    """Send times (seconds from the step's start) of ``n`` Poisson arrivals; the first at 0."""
    out, t = [], 0.0
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate_rps)
    return out


def _from_trace(result: _Result, body: dict[str, Any]) -> None:
    trace = body.get("trace") or {}
    for timing in trace.get("timings", []):
        stage = timing["stage"]
        result.stages[stage] = result.stages.get(stage, 0.0) + float(timing["duration_ms"])
    if "total_ms" in trace:
        result.server_ms = float(trace["total_ms"])
    result.cost_usd = float((trace.get("cost") or {}).get("usd", 0.0))
    answer = body.get("answer") or {}
    result.abstained = answer.get("abstained")


async def _query(
    client: httpx.AsyncClient, question: str, headers: dict[str, str], started: float
) -> _Result:
    loop = asyncio.get_running_loop()
    r = await client.post("/v1/query", json={"question": question}, headers=headers)
    result = _Result(status=str(r.status_code))
    result.latency_ms = (loop.time() - started) * 1000.0
    if r.status_code == 200:
        _from_trace(result, r.json())
    return result


async def _stream(
    client: httpx.AsyncClient, question: str, headers: dict[str, str], started: float
) -> _Result:
    loop = asyncio.get_running_loop()
    async with client.stream(
        "POST", "/v1/query/stream", json={"question": question}, headers=headers
    ) as r:
        result = _Result(status=str(r.status_code))
        if r.status_code != 200:
            await r.aread()
        else:
            event = ""
            async for line in r.aiter_lines():
                if line.startswith("event: "):
                    event = line[len("event: ") :]
                elif line.startswith("data: "):
                    if event == "sentence" and result.first_sentence_ms is None:
                        result.first_sentence_ms = (loop.time() - started) * 1000.0
                    elif event == "done":
                        _from_trace(result, json.loads(line[len("data: ") :]))
                    elif event == "error":
                        error = json.loads(line[len("data: ") :]).get("error", "unknown")
                        result.status = f"stream_error:{error}"
    result.latency_ms = (loop.time() - started) * 1000.0
    return result


async def _fire(
    client: httpx.AsyncClient,
    endpoint: Endpoint,
    question: str,
    scheduled: float,
    headers: dict[str, str],
    budget: Budget,
) -> _Result | None:
    loop = asyncio.get_running_loop()
    delay = scheduled - loop.time()
    if delay > 0:
        await asyncio.sleep(delay)
    if not budget.admit():
        return None
    lag_ms = max(0.0, (loop.time() - scheduled) * 1000.0)
    try:
        call = _stream if endpoint == "stream" else _query
        result = await call(client, question, headers, scheduled)
    except httpx.TimeoutException:
        result = _Result(status="timeout", latency_ms=(loop.time() - scheduled) * 1000.0)
    except httpx.HTTPError as exc:
        result = _Result(
            status=f"error:{type(exc).__name__}", latency_ms=(loop.time() - scheduled) * 1000.0
        )
    budget.settle(result.cost_usd)
    result.send_lag_ms = lag_ms
    return result


def _stage_percentiles(results: Sequence[_Result], q: float) -> dict[str, float]:
    stages = sorted({s for r in results for s in r.stages})
    return {
        s: round(percentile([r.stages[s] for r in results if s in r.stages], q), 1) for s in stages
    }


def summarise(offered_rps: float, results: Sequence[_Result | None], wall_s: float) -> StepReport:
    sent = [r for r in results if r is not None]
    ok = [r for r in sent if r.status == "200"]
    return StepReport(
        offered_rps=offered_rps,
        requests=len(sent),
        ok=len(ok),
        errors=dict(Counter(r.status for r in sent if r.status != "200")),
        skipped_for_budget=sum(1 for r in results if r is None),
        wall_s=round(wall_s, 2),
        throughput_rps=round(len(ok) / wall_s, 2) if wall_s > 0 else 0.0,
        latency_ms=Percentiles.of([r.latency_ms for r in ok]),
        server_ms=Percentiles.of([r.server_ms for r in ok if r.server_ms is not None]),
        answered_ms=Percentiles.of([r.latency_ms for r in ok if r.abstained is False]),
        stage_p50_ms=_stage_percentiles(ok, 50),
        stage_p95_ms=_stage_percentiles(ok, 95),
        first_sentence_ms=Percentiles.of(
            [r.first_sentence_ms for r in ok if r.first_sentence_ms is not None]
        ),
        abstained=sum(1 for r in ok if r.abstained),
        max_send_lag_ms=round(max((r.send_lag_ms for r in sent), default=0.0), 1),
        cost_usd=round(sum(r.cost_usd for r in sent), 6),
    )


async def run_step(
    client: httpx.AsyncClient,
    endpoint: Endpoint,
    questions: Sequence[str],
    rate_rps: float,
    rng: random.Random,
    headers: dict[str, str],
    budget: Budget,
) -> StepReport:
    loop = asyncio.get_running_loop()
    offsets = poisson_offsets(rate_rps, len(questions), rng)
    start = loop.time() + 0.05
    tasks = [
        asyncio.create_task(_fire(client, endpoint, q, start + off, headers, budget))
        for q, off in zip(questions, offsets, strict=True)
    ]
    results = await asyncio.gather(*tasks)
    return summarise(rate_rps, results, loop.time() - start)


async def run_load(
    client: httpx.AsyncClient,
    questions: Sequence[str],
    rates: Sequence[float],
    *,
    requests_per_step: int | None = None,
    duration_s: float | None = None,
    endpoint: Endpoint = "query",
    api_key: str | None = None,
    seed: int = 7,
    max_cost_usd: float | None = None,
    cost_estimate_usd: float = 0.003,
    max_error_rate: float = 0.1,
    stop_p95_ms: float = 30_000.0,
    label: str = "",
    git_sha: str | None = None,
) -> LoadReport:
    """Step through ``rates``; each step sends ``requests_per_step`` requests, or
    ``rate * duration_s``. Stops early on saturation or when the budget is reached."""
    if (requests_per_step is None) == (duration_s is None):
        raise ValueError("give exactly one of requests_per_step and duration_s")
    started_at = datetime.now(UTC)
    rng = random.Random(seed)
    pool = list(questions)
    rng.shuffle(pool)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    budget = Budget(max_cost_usd, cost_estimate_usd)
    ready = await client.get("/readyz")
    is_json = ready.headers.get("content-type", "").startswith("application/json")
    server = ready.json() if is_json else {}
    steps: list[StepReport] = []
    stopped: str | None = None
    cursor = 0
    for rate in rates:
        n = requests_per_step or max(1, round(rate * (duration_s or 0.0)))
        batch = [pool[(cursor + i) % len(pool)] for i in range(n)]
        cursor += n
        step = await run_step(client, endpoint, batch, rate, rng, headers, budget)
        steps.append(step)
        error_rate = sum(step.errors.values()) / step.requests if step.requests else 0.0
        if step.skipped_for_budget:
            stopped = f"budget: ${budget.spent:.4f} of ${max_cost_usd:.2f} spent"
            break
        if error_rate > max_error_rate:
            stopped = f"saturated at {rate:g} rps: {error_rate:.0%} errors"
            break
        if step.latency_ms is not None and step.latency_ms.p95 > stop_p95_ms:
            stopped = f"saturated at {rate:g} rps: p95 {step.latency_ms.p95:.0f} ms"
            break
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or endpoint
    return LoadReport(
        run_id=f"{started_at:%Y%m%dT%H%M%SZ}-{slug}",
        label=label,
        started_at=started_at,
        git_sha=git_sha,
        target=str(client.base_url),
        endpoint=endpoint,
        server=server,
        questions=len(pool),
        seed=seed,
        steps=steps,
        stopped=stopped,
        cost_usd=round(budget.spent, 6),
        budget_usd=max_cost_usd,
    )


def _ms(p: Percentiles | None, key: str) -> str:
    return "-" if p is None else f"{getattr(p, key):,.0f}"


def render_markdown(report: LoadReport) -> str:
    space = report.server.get("embedding_space") or {}
    path = "/v1/query/stream" if report.endpoint == "stream" else "/v1/query"
    chunks = report.server.get("chunks")
    lines = [
        f"# Load test: {report.label or report.run_id}",
        "",
        f"- Run `{report.run_id}` at {report.started_at:%Y-%m-%d %H:%M} UTC, git "
        f"`{(report.git_sha or 'unknown')[:8]}`",
        f"- `POST {path}` on {report.target}, store `{report.server.get('store', '?')}` with "
        f"{chunks:,} chunks"
        if isinstance(chunks, int)
        else f"- `POST {path}` on {report.target}",
        f"- Embedding space `{space.get('model', '?')}` ({space.get('dimensions', '?')} dims)",
        f"- {report.questions} distinct questions, Poisson arrivals, seed {report.seed}; "
        "latency is measured from each request's scheduled send time",
        f"- Cost: ${report.cost_usd:.4f}"
        + (f" of a ${report.budget_usd:.2f} cap" if report.budget_usd is not None else ""),
    ]
    if report.stopped:
        lines.append(f"- Stopped early: {report.stopped}")
    stream = report.endpoint == "stream"
    head = (
        "| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms "
        "| Server p95 ms |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    if stream:
        head += " Answered p50 / p95 ms | First sentence p50 / p95 ms |"
        sep += "---|---|"
    lines += ["", head, sep]
    for s in report.steps:
        errors = ", ".join(f"{k}: {v}" for k, v in sorted(s.errors.items())) or "0"
        row = (
            f"| {s.offered_rps:g} | {s.requests} | {s.ok} | {errors} | {s.throughput_rps:g} | "
            f"{_ms(s.latency_ms, 'p50')} | {_ms(s.latency_ms, 'p95')} | "
            f"{_ms(s.latency_ms, 'p99')} | {_ms(s.server_ms, 'p95')} |"
        )
        if stream:
            row += (
                f" {_ms(s.answered_ms, 'p50')} / {_ms(s.answered_ms, 'p95')} |"
                f" {_ms(s.first_sentence_ms, 'p50')} / {_ms(s.first_sentence_ms, 'p95')} |"
            )
        lines.append(row)
    stages = sorted({k for s in report.steps for k in s.stage_p95_ms})
    if stages:
        lines += [
            "",
            "Server stage p50 / p95 (ms):",
            "",
            "| Offered rps | " + " | ".join(stages) + " |",
            "|---|" + "---|" * len(stages),
        ]
        for s in report.steps:
            cells = [
                f"{s.stage_p50_ms[k]:,.0f} / {s.stage_p95_ms[k]:,.0f}"
                if k in s.stage_p95_ms
                else "-"
                for k in stages
            ]
            lines.append(f"| {s.offered_rps:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
