"""Load-test tooling: simulated latency, the open-loop generator, the budget guard, the seeder."""

import random
import re
import time

import httpx
import pytest
from typer.testing import CliRunner

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.bench.load import Budget, poisson_offsets, render_markdown, run_load
from hybrid_rag.bench.seed import seed_documents, synthetic_documents, vocabulary
from hybrid_rag.cli import app as cli
from hybrid_rag.config import Settings, SimulatedLatency
from hybrid_rag.domain.models import ChunkingConfig
from hybrid_rag.evals.metrics import percentile
from hybrid_rag.factory import build_providers
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.delay import DelayedLLM, LatencyModel, with_simulated_latency
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage, Completion
from hybrid_rag.storage.memory import InMemoryChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

QUESTIONS = [
    "When are refunds issued to the payment method?",
    "What does error E-4012 mean?",
    "What is the capital of France?",
]


# ------------------------------------------------------------------ simulated latency ---


def test_latency_model_matches_its_median_and_p95() -> None:
    model = LatencyModel((400.0, 900.0), random.Random(1))
    samples = [model.sample_s() * 1000 for _ in range(20_000)]
    assert percentile(samples, 50) == pytest.approx(400, rel=0.04)
    assert percentile(samples, 95) == pytest.approx(900, rel=0.06)
    assert min(samples) > 0


def test_simulated_latency_only_wraps_the_fakes() -> None:
    fakes = {"embedding": {"kind": "fake"}, "reranker": {"kind": "fake"}, "llm": {"kind": "fake"}}
    slow = {"embed_ms": [10, 20], "rerank_ms": [10, 20], "generate_ms": [10, 20]}
    embedder, reranker, llm = build_providers(
        Settings.model_validate({**fakes, "fake_latency": slow})
    )
    assert type(embedder).__name__ == "DelayedEmbedder" and embedder.model == "nomic-embed-text"
    assert reranker is not None and reranker.name == "fake-overlap"
    assert type(llm).__name__ == "DelayedLLM"
    real = Settings.model_validate({**fakes, "llm": {"kind": "openai_compatible"}})
    with pytest.raises(ValueError, match="llm use real ones"):
        build_providers(
            real.model_copy(update={"fake_latency": SimulatedLatency.model_validate(slow)})
        )
    with pytest.raises(ValueError, match="median"):
        SimulatedLatency(embed_ms=(30, 20))
    plain_embedder, _, _ = build_providers(Settings.model_validate(fakes))
    assert isinstance(plain_embedder, HashingEmbedder)


async def test_a_delayed_stream_spreads_the_generation_time() -> None:
    _, _, llm = with_simulated_latency(
        SimulatedLatency(generate_ms=(200, 200.0001), first_token_share=0.5),
        HashingEmbedder(DIMS),
        None,
        ExtractiveLLM(),
    )
    assert isinstance(llm, DelayedLLM)
    messages = [ChatMessage("user", "<question>q</question>")]
    started = time.perf_counter()
    first: float | None = None
    items = []
    async for item in llm.stream(messages):
        if first is None:
            first = time.perf_counter() - started
        items.append(item)
    total = time.perf_counter() - started
    assert isinstance(items[-1], Completion)
    assert "".join(i for i in items if isinstance(i, str)) == items[-1].text
    assert first is not None and 0.08 < first < 0.18 and total >= 0.19


# ------------------------------------------------------------------ generator pieces ---


def test_poisson_arrivals_have_the_requested_rate() -> None:
    offsets = poisson_offsets(20.0, 4000, random.Random(3))
    assert offsets[0] == 0.0 and offsets == sorted(offsets)
    assert offsets[-1] / (len(offsets) - 1) == pytest.approx(1 / 20, rel=0.05)
    assert poisson_offsets(20.0, 10, random.Random(3)) == offsets[:10]


def test_the_budget_counts_requests_in_flight_at_the_worst_price() -> None:
    budget = Budget(0.01, estimate_usd=0.003)
    assert budget.admit() and budget.admit() and budget.admit()  # 0.009 projected
    assert not budget.admit()  # 0.012 would pass the cap
    budget.settle(0.004)  # costlier than estimated: now the price per request
    assert budget.per_request == 0.004 and budget.spent == 0.004
    assert not budget.admit()  # 0.004 spent + 3 x 0.004 in flight > 0.01
    budget.settle(0.001)
    budget.settle(0.001)
    assert budget.admit()  # 0.006 spent + 1 x 0.004
    unlimited = Budget(None, 1.0)
    assert all(unlimited.admit() for _ in range(100))


# ------------------------------------------------------------------ end to end ---


def _app(**settings: object) -> httpx.AsyncClient:
    s = Settings.model_validate(
        {
            "embedding": {"kind": "fake", "dimensions": DIMS},
            "chunking": {"tokenizer": "regex", "max_tokens": 64, "overlap_tokens": 8},
            "fake_latency": {"embed_ms": [3, 6], "rerank_ms": [3, 6], "generate_ms": [10, 20]},
            **settings,
        }
    )
    embedder, reranker, llm = with_simulated_latency(
        s.fake_latency, HashingEmbedder(DIMS), OverlapReranker(), ExtractiveLLM()
    )
    container = Container.assemble(
        s,
        store=InMemoryChunkStore(),
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        pricing=_pricing(),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    client = httpx.AsyncClient(transport=transport, base_url="http://bench")
    client._container = container  # type: ignore[attr-defined]
    return client


def _pricing() -> PriceTable:
    return PriceTable.load(PRICING_FILE)


async def _ingest(client: httpx.AsyncClient) -> None:
    container: Container = client._container  # type: ignore[attr-defined]
    await container.ingestion.ingest(CORPUS)


@pytest.mark.parametrize("endpoint", ["query", "stream"])
async def test_a_run_steps_through_the_rates(endpoint: str) -> None:
    async with _app() as client:
        await _ingest(client)
        report = await run_load(
            client,
            QUESTIONS,
            [40.0, 80.0],
            requests_per_step=12,
            endpoint=endpoint,  # type: ignore[arg-type]
            label="unit test",
        )
    assert report.stopped is None and [s.offered_rps for s in report.steps] == [40.0, 80.0]
    for step in report.steps:
        assert step.requests == step.ok == 12 and step.errors == {}
        assert step.latency_ms is not None and step.server_ms is not None
        assert step.latency_ms.p50 >= step.server_ms.p50 * 0.5
        assert {"embed_query", "rerank", "retrieve_dense"} <= step.stage_p95_ms.keys()
        assert 0 < step.abstained < 12  # the off-topic question abstains, the others answer
        if endpoint == "stream":
            assert step.first_sentence_ms is not None
            assert step.first_sentence_ms.max <= step.latency_ms.max  # answered ones only
            assert step.answered_ms is not None
            assert step.first_sentence_ms.p50 <= step.answered_ms.p50  # like for like
    assert report.server["store"] == "memory" and report.run_id.endswith("unit-test")
    markdown = render_markdown(report)
    assert "| 40 | 12 | 12 | 0 |" in markdown and "rerank" in markdown
    assert ("First sentence" in markdown) == (endpoint == "stream")


async def test_errors_stop_the_run_and_are_counted_by_status() -> None:
    async with _app(auth={"enabled": True}) as client:
        report = await run_load(client, QUESTIONS, [50.0, 100.0], requests_per_step=5)
    assert len(report.steps) == 1 and report.steps[0].errors == {"401": 5}
    assert report.stopped == "saturated at 50 rps: 100% errors"


async def test_the_budget_stops_the_run_before_the_cap() -> None:
    async with _app() as client:
        await _ingest(client)
        report = await run_load(
            client,
            QUESTIONS,
            [50.0, 100.0],
            requests_per_step=5,
            max_cost_usd=0.0,
            cost_estimate_usd=0.001,
        )
    assert report.steps[0].requests == 0 and report.steps[0].skipped_for_budget == 5
    assert report.stopped is not None and report.stopped.startswith("budget")
    with pytest.raises(ValueError, match="exactly one"):
        async with _app() as client:
            await run_load(client, QUESTIONS, [1.0])


def test_the_load_command_needs_a_step_size() -> None:
    result = CliRunner().invoke(cli, ["bench", "load", "--rates", "1"])
    # Typer may render the error in a coloured, boxed panel that wraps the message.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    plain = " ".join(re.sub(r"[│╭╮╰╯─]", " ", plain).split())
    assert result.exit_code == 2 and "exactly one of --requests and --duration" in plain


# ------------------------------------------------------------------ seeder ---


async def test_synthetic_documents_are_one_chunk_per_section() -> None:
    words, weights = vocabulary([d.text for d in CORPUS])
    assert words and weights == sorted(weights, reverse=True)
    docs = synthetic_documents(6, 4, words, weights, seed=1)
    assert docs == synthetic_documents(6, 4, words, weights, seed=1)  # deterministic
    assert docs[0].doc_id == "synthetic-000000" and docs[0].text.count("## Section") == 4
    store = InMemoryChunkStore()
    chunking = ChunkingConfig(tokenizer="regex")
    outcomes = await seed_documents(
        IngestionPipeline(store, HashingEmbedder(DIMS), chunking), docs, chunking, concurrency=3
    )
    assert len(outcomes) == 6
    assert await store.count_chunks() == 6 * 4


def test_serve_sheds_load_by_default_only_on_windows() -> None:
    from hybrid_rag.cli import WINDOWS_CONCURRENCY_LIMIT, serve_concurrency_limit

    assert serve_concurrency_limit(None, "win32") == WINDOWS_CONCURRENCY_LIMIT < 512
    assert serve_concurrency_limit(None, "linux") is None
    assert serve_concurrency_limit(300, "win32") == 300
