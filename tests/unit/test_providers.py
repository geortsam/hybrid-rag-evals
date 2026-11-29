import json
import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast

import httpx
import openai
import pytest
import respx
from openai import AsyncOpenAI

from hybrid_rag.config import EmbeddingSettings, RerankerSettings
from hybrid_rag.providers.base import EmbeddingProvider, ProviderError, Reranker
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.openai_compat import OpenAICompatibleEmbedder
from hybrid_rag.providers.rerankers import HttpReranker, sigmoid

# --------------------------------------------------------- openai-compatible ---


class StubEmbeddings:
    """Mimics ``client.embeddings`` and returns items out of order, like some servers do."""

    def __init__(self, dims: int, *, fail: bool = False, wrong_dim: bool = False) -> None:
        self.dims = dims
        self.fail = fail
        self.wrong_dim = wrong_dim
        self.batches: list[list[str]] = []

    async def create(self, *, model: str, input: Sequence[str], encoding_format: str) -> Any:
        if self.fail:
            raise openai.OpenAIError("connection refused")
        self.batches.append(list(input))
        dims = self.dims + (1 if self.wrong_dim else 0)
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 1.0] + [0.0] * (dims - 2))
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(
            data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=len(input) * 3)
        )


def make_embedder(stub: StubEmbeddings, **overrides: Any) -> OpenAICompatibleEmbedder:
    settings = EmbeddingSettings(model="m", dimensions=stub.dims, **overrides)
    client = cast("AsyncOpenAI", SimpleNamespace(embeddings=stub))
    return OpenAICompatibleEmbedder(settings, client=client)


async def test_openai_embedder_batches_orders_and_normalises() -> None:
    stub = StubEmbeddings(dims=8)
    emb = make_embedder(stub, batch_size=2, document_prefix="search_document: ")
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    out = await emb.embed_documents(texts)
    assert [len(b) for b in stub.batches] == [2, 2, 1]
    assert stub.batches[0][0] == "search_document: a"
    # Server returned items reversed; output must follow input order (x/y encodes length).
    for text, vec in zip(texts, out.vectors, strict=True):
        assert vec[0] / vec[1] == pytest.approx(len("search_document: " + text))
        assert math.fsum(x * x for x in vec) == pytest.approx(1.0)
    assert out.usage.prompt_tokens == 15
    assert isinstance(emb, EmbeddingProvider)


async def test_openai_embedder_query_prefix() -> None:
    stub = StubEmbeddings(dims=8)
    await make_embedder(stub, query_prefix="search_query: ").embed_query("refunds")
    assert stub.batches == [["search_query: refunds"]]


async def test_openai_embedder_rejects_dimension_mismatch() -> None:
    with pytest.raises(ProviderError, match="dim 9"):
        await make_embedder(StubEmbeddings(dims=8, wrong_dim=True)).embed_query("x")


async def test_openai_embedder_wraps_sdk_errors() -> None:
    with pytest.raises(ProviderError, match="connection refused"):
        await make_embedder(StubEmbeddings(dims=8, fail=True)).embed_documents(["x"])


async def test_openai_embedder_empty_input_makes_no_call() -> None:
    stub = StubEmbeddings(dims=8)
    out = await make_embedder(stub).embed_documents([])
    assert out.vectors == [] and stub.batches == []


# ----------------------------------------------------------------- rerankers ---


def test_sigmoid_is_stable_at_extremes() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == pytest.approx(0.0)
    assert sigmoid(2.0) + sigmoid(-2.0) == pytest.approx(1.0)


def http_reranker(style: str, **kw: Any) -> HttpReranker:
    s = RerankerSettings.model_validate(
        {"kind": "http", "base_url": "http://rr", "api_style": style, "model": "bge", **kw}
    )
    return HttpReranker(s, client=httpx.AsyncClient(base_url="http://rr"))


@respx.mock
async def test_tei_reranker_maps_scores_by_index() -> None:
    route = respx.post("http://rr/rerank").mock(
        return_value=httpx.Response(
            200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]
        )
    )
    rr = http_reranker("tei")
    out = await rr.score("q", ["a", "b"])
    assert out.scores == [0.2, 0.9]
    assert (out.usage.model, out.usage.search_units, out.usage.reported_cost_usd) == (
        "bge",
        0,
        None,
    )
    assert json.loads(route.calls[0].request.content) == {
        "query": "q",
        "texts": ["a", "b"],
        "raw_scores": False,
    }
    assert isinstance(rr, Reranker)


@respx.mock
async def test_cohere_style_reranker_batches_and_clamps() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        docs = json.loads(request.content)["documents"]
        results = [
            {"index": i, "relevance_score": 1.2 if d == "c" else 0.5} for i, d in enumerate(docs)
        ]
        return httpx.Response(200, json={"results": results})

    route = respx.post("http://rr/v1/rerank").mock(side_effect=respond)
    rr = http_reranker("cohere", batch_size=2)
    assert (await rr.score("q", ["a", "b", "c"])).scores == [0.5, 0.5, 1.0]
    assert route.call_count == 2


@respx.mock
async def test_http_reranker_retries_transient_errors_only() -> None:
    route = respx.post("http://rr/rerank").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json=[{"index": 0, "score": 0.7}]),
        ]
    )
    assert (await http_reranker("tei", max_retries=2).score("q", ["a"])).scores == [0.7]
    assert route.call_count == 2

    respx.post("http://rr/rerank").mock(return_value=httpx.Response(400))
    with pytest.raises(ProviderError, match="400"):
        await http_reranker("tei", max_retries=2).score("q", ["a"])


@respx.mock
async def test_http_reranker_rejects_incomplete_responses() -> None:
    partial = httpx.Response(200, json=[{"index": 0, "score": 1}])
    respx.post("http://rr/rerank").mock(return_value=partial)
    with pytest.raises(ProviderError, match="every passage"):
        await http_reranker("tei").score("q", ["a", "b"])


def test_http_reranker_requires_base_url() -> None:
    with pytest.raises(ValueError, match="BASE_URL"):
        HttpReranker(RerankerSettings(kind="http"))


# --------------------------------------------------------------------- fakes ---


async def test_hashing_embedder_is_deterministic_normalised_and_fuzzy() -> None:
    e = HashingEmbedder(dimensions=128)
    a, b, c = (await e.embed_documents(["refund policy", "refunds policy", "laptop setup"])).vectors
    assert (await e.embed_documents(["refund policy"])).vectors[0] == a
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)

    def dot(u: list[float], v: list[float]) -> float:
        return sum(x * y for x, y in zip(u, v, strict=True))

    assert dot(a, b) > dot(a, c)


async def test_overlap_reranker() -> None:
    rr = OverlapReranker()
    out = await rr.score("refund days", ["Refunds take 5 days", "refund in 30 days", "x"])
    assert out.scores == [0.5, 1.0, 0.0]
    assert not out.usage.billable
    assert (await rr.score("the of", ["anything"])).scores == [0.0]


@respx.mock
async def test_cohere_style_reranker_reads_billed_usage() -> None:
    def openrouter(request: httpx.Request) -> httpx.Response:
        docs = json.loads(request.content)["documents"]
        results = [{"index": i, "relevance_score": 0.5} for i in range(len(docs))]
        return httpx.Response(
            200, json={"results": results, "usage": {"search_units": 1, "cost": 0.002}}
        )

    respx.post("http://rr/v1/rerank").mock(side_effect=openrouter)
    out = await http_reranker("cohere", batch_size=2).score("q", ["a", "b", "c"])
    assert out.usage.model == "bge"
    assert out.usage.search_units == 2  # two batches, one search unit each
    assert out.usage.reported_cost_usd == pytest.approx(0.004)


@respx.mock
async def test_cohere_native_billed_units_and_missing_cost() -> None:
    respx.post("http://rr/v1/rerank").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [{"index": 0, "relevance_score": 0.9}],
                "meta": {"billed_units": {"search_units": 1}},
            },
        )
    )
    out = await http_reranker("cohere").score("q", ["a"])
    assert (out.usage.search_units, out.usage.reported_cost_usd) == (1, None)


async def test_openai_embedder_sums_reported_cost_only_when_every_batch_reports_it() -> None:
    class CostingStub(StubEmbeddings):
        def __init__(self, costs: list[Any]) -> None:
            super().__init__(dims=8)
            self.costs = costs

        async def create(self, *, model: str, input: Sequence[str], encoding_format: str) -> Any:
            resp = await super().create(model=model, input=input, encoding_format=encoding_format)
            resp.usage.cost = self.costs[len(self.batches) - 1]
            return resp

    full = await make_embedder(CostingStub([1e-6, 2e-6]), batch_size=2).embed_documents(
        ["a", "b", "c"]
    )
    assert full.usage.reported_cost_usd == pytest.approx(3e-6)
    partial = await make_embedder(CostingStub([1e-6, None]), batch_size=2).embed_documents(
        ["a", "b", "c"]
    )
    assert partial.usage.reported_cost_usd is None  # fall back to the price table


async def test_http_reranker_closes_only_its_own_client() -> None:
    owned = HttpReranker(RerankerSettings(kind="http", base_url="http://rr"))
    await owned.aclose()
    assert owned._client.is_closed
    shared = httpx.AsyncClient(base_url="http://rr")
    await http_reranker_with(shared).aclose()
    assert not shared.is_closed
    await shared.aclose()


def http_reranker_with(client: httpx.AsyncClient) -> HttpReranker:
    s = RerankerSettings(kind="http", base_url="http://rr", api_style="cohere", model="bge")
    return HttpReranker(s, client=client)
