import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.evals.cassette import Cassette, CassetteLLM, CassetteMissError, CassetteReranker
from hybrid_rag.evals.runner import _cost_by_model
from hybrid_rag.generation.fake_llm import ScriptedLLM
from hybrid_rag.observability.cost import ModelPrice, PriceTable
from hybrid_rag.providers.base import Reranked
from hybrid_rag.providers.llm import ChatMessage, Completion


class BilledReranker:
    name = "billed"

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        return Reranked(
            scores=[0.5] * len(passages),
            usage=TokenUsage(model="rr", search_units=1, reported_cost_usd=0.002),
        )


async def test_rerank_usage_is_recorded_and_replayed(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    rec = Cassette(path, "record")
    recorded = await CassetteReranker(BilledReranker(), rec, name="billed").score("q", ["a"])
    rec.save()
    replayed = await CassetteReranker(None, Cassette(path, "replay"), name="billed").score(
        "q", ["a"]
    )
    assert replayed == recorded
    assert replayed.usage.search_units == 1 and replayed.usage.reported_cost_usd == 0.002


async def test_rerank_entries_without_usage_fail_loudly(tmp_path: Path) -> None:
    path = tmp_path / "old.jsonl"
    rec = Cassette(path, "record")
    payload = {"model": "billed", "query": "q", "passages": ["a"]}
    rec.put("rerank", payload, {"scores": [0.5]})  # shape written before usage tracking
    rec.save()
    reranker = CassetteReranker(None, Cassette(path, "replay"), name="billed")
    with pytest.raises(CassetteMissError, match="without usage"):
        await reranker.score("q", ["a"])
    assert "usage" not in json.loads(path.read_text(encoding="utf-8").splitlines()[0])["response"]


def test_cost_by_model_uses_reported_cost_then_price_table() -> None:
    table = PriceTable(models={"gen": ModelPrice(input_per_mtok=1.0)})
    usages = [
        TokenUsage(model="gen", prompt_tokens=2_000),
        TokenUsage(model="gen", prompt_tokens=1_000),
        TokenUsage(model="rr", search_units=1, reported_cost_usd=0.002),
        TokenUsage(model="unknown", prompt_tokens=5),  # unpriceable: left out, flagged elsewhere
    ]
    assert _cost_by_model(usages, table) == pytest.approx({"gen": 0.003, "rr": 0.002})


class Closable:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


async def test_run_eval_closes_providers_it_built_but_not_injected_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hybrid_rag.evals import runner
    from hybrid_rag.evals.config_file import load_eval_config
    from hybrid_rag.evals.dataset import load_dataset
    from hybrid_rag.generation.fake_llm import ExtractiveLLM
    from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
    from tests.conftest import REPO_ROOT

    class ClosingLLM(ExtractiveLLM, Closable):
        def __init__(self) -> None:
            ExtractiveLLM.__init__(self)
            Closable.__init__(self)

    cfg = load_eval_config(REPO_ROOT / "evals" / "configs" / "offline.yaml")
    corpus = load_dataset(REPO_ROOT / "evals" / "datasets" / "golden_v1.yaml")

    def fresh() -> runner.Providers:
        return runner.Providers(HashingEmbedder(dimensions=256), OverlapReranker(), ClosingLLM())

    built = fresh()
    monkeypatch.setattr(runner, "build_providers", lambda s, c: built)
    await runner.run_eval(corpus, cfg.settings, cfg.eval, cfg.gate)
    assert isinstance(built.llm, ClosingLLM) and built.llm.closed

    injected = fresh()
    await runner.run_eval(corpus, cfg.settings, cfg.eval, cfg.gate, providers=injected)
    assert isinstance(injected.llm, ClosingLLM) and not injected.llm.closed


async def test_streamed_and_plain_calls_share_one_recording(tmp_path: Path) -> None:
    path = tmp_path / "chat.jsonl"
    messages = [ChatMessage("user", "q")]
    rec = Cassette(path, "record")
    inner = ScriptedLLM(["Refunds take five days [a:c0001]."])
    items = [i async for i in CassetteLLM(inner, rec, model="m").stream(messages)]
    assert "".join(i for i in items if isinstance(i, str)) == "Refunds take five days [a:c0001]."
    assert len(items) > 2  # passed through piece by piece while recording
    rec.save()

    replay = Cassette(path, "replay")
    plain = await CassetteLLM(None, replay, model="fake-scripted").complete(messages)
    assert plain.text == "Refunds take five days [a:c0001]."
    streamed = [i async for i in CassetteLLM(None, replay, model="fake-scripted").stream(messages)]
    final = streamed[-1]
    assert isinstance(final, Completion) and final == plain
    assert "".join(i for i in streamed if isinstance(i, str)) == plain.text
    assert replay.hits == 2 and replay.misses == 0
