from types import SimpleNamespace
from typing import Any, cast

import openai
import pytest
from openai import AsyncOpenAI

from hybrid_rag.config import LLMSettings
from hybrid_rag.domain.models import ABSTENTION_MESSAGE
from hybrid_rag.generation.fake_llm import ExtractiveLLM, ScriptedLLM
from hybrid_rag.generation.prompts import build_prompt
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import ChatMessage, LLMProvider, OpenAICompatibleLLM
from tests.conftest import scored_chunk

MESSAGES = (ChatMessage("system", "rules"), ChatMessage("user", "question"))


class StubChat:
    def __init__(self, *, fail: bool = False, choices: bool = True) -> None:
        self.kwargs: dict[str, Any] = {}
        self.fail = fail
        self.choices = choices

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.fail:
            raise openai.OpenAIError("connection reset")
        choice = SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="stop")
        return SimpleNamespace(
            choices=[choice] if self.choices else [],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )


def openai_llm(stub: StubChat, **overrides: Any) -> OpenAICompatibleLLM:
    client = SimpleNamespace(chat=SimpleNamespace(completions=stub))
    return OpenAICompatibleLLM(
        LLMSettings(model="m", **overrides), client=cast("AsyncOpenAI", client)
    )


async def test_openai_llm_request_and_response_mapping() -> None:
    stub = StubChat()
    llm = openai_llm(stub, seed=3, max_output_tokens=50)
    out = await llm.complete(MESSAGES)
    assert stub.kwargs == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "question"},
        ],
        "temperature": 0.0,
        "max_tokens": 50,
        "seed": 3,
    }
    assert out.text == "hi" and out.finish_reason == "stop"
    assert (out.usage.prompt_tokens, out.usage.completion_tokens) == (10, 2)
    assert isinstance(llm, LLMProvider)


async def test_openai_llm_max_completion_tokens_and_no_seed() -> None:
    stub = StubChat()
    await openai_llm(stub, seed=None, max_tokens_param="max_completion_tokens").complete(MESSAGES)
    assert "max_completion_tokens" in stub.kwargs
    assert "max_tokens" not in stub.kwargs and "seed" not in stub.kwargs


async def test_openai_llm_errors_become_provider_errors() -> None:
    with pytest.raises(ProviderError, match="connection reset"):
        await openai_llm(StubChat(fail=True)).complete(MESSAGES)
    with pytest.raises(ProviderError, match="no choices"):
        await openai_llm(StubChat(choices=False)).complete(MESSAGES)


class StubMessages:
    def __init__(self, error: Exception | None = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.error = error

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="..."),
                SimpleNamespace(type="text", text="Answer "),
                SimpleNamespace(type="text", text="[a:c0001]."),
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=3),
            stop_reason="max_tokens",
        )


async def test_anthropic_adapter_maps_system_prompt_and_usage() -> None:
    anthropic = pytest.importorskip("anthropic")
    from hybrid_rag.providers.anthropic_llm import AnthropicLLM

    stub = StubMessages()
    llm = AnthropicLLM(
        LLMSettings(kind="anthropic", model="claude-x"), client=SimpleNamespace(messages=stub)
    )
    out = await llm.complete(MESSAGES)
    assert stub.kwargs == {
        "model": "claude-x",
        "max_tokens": 800,
        "system": "rules",
        "messages": [{"role": "user", "content": "question"}],
    }  # no temperature: the current API rejects it
    assert out.text == "Answer [a:c0001]."
    assert out.finish_reason == "length"
    assert (out.usage.prompt_tokens, out.usage.completion_tokens) == (5, 3)

    failing = AnthropicLLM(
        LLMSettings(kind="anthropic", model="claude-x"),
        client=SimpleNamespace(messages=StubMessages(anthropic.AnthropicError("overloaded"))),
    )
    with pytest.raises(ProviderError, match="overloaded"):
        await failing.complete(MESSAGES)


async def test_extractive_llm_quotes_and_cites_or_abstains() -> None:
    ctx = [
        scored_chunk("billing", 0, "## Refunds\n\nRefunds take five business days. Call us."),
        scored_chunk("errors", 0, "E-4012 means the key expired.", rank=2),
    ]
    llm = ExtractiveLLM()
    out = await llm.complete(build_prompt("How many days do refunds take?", ctx).messages)
    assert out.text == "Refunds take five business days [billing:c0000]."
    out = await llm.complete(build_prompt("Who won the match?", ctx).messages)
    assert out.text == ABSTENTION_MESSAGE


async def test_scripted_llm_exhaustion_and_callable() -> None:
    llm = ScriptedLLM(["one"])
    assert (await llm.complete(MESSAGES)).text == "one"
    with pytest.raises(ProviderError, match="exhausted"):
        await llm.complete(MESSAGES)
    echo = ScriptedLLM(lambda msgs: msgs[-1].content.upper())
    assert (await echo.complete(MESSAGES)).text == "QUESTION"


@pytest.mark.parametrize(
    ("usage_extra", "expected"),
    [
        ({"cost": 0.00042}, 0.00042),
        ({"cost": 0.00042, "is_byok": True}, None),  # upstream bills separately
        ({}, None),
        ({"cost": "free"}, None),
    ],
)
async def test_openai_llm_reads_provider_reported_cost(
    usage_extra: dict[str, Any], expected: float | None
) -> None:
    class CostingChat(StubChat):
        async def create(self, **kwargs: Any) -> Any:
            resp = await super().create(**kwargs)
            for k, v in usage_extra.items():
                setattr(resp.usage, k, v)
            return resp

    out = await openai_llm(CostingChat()).complete(MESSAGES)
    assert out.usage.reported_cost_usd == expected


async def test_openai_adapters_close_only_clients_they_created() -> None:
    from hybrid_rag.config import EmbeddingSettings
    from hybrid_rag.providers.openai_compat import OpenAICompatibleEmbedder

    owned = OpenAICompatibleLLM(LLMSettings(model="m", base_url="http://127.0.0.1:9/v1"))
    await owned.aclose()
    assert owned._client.is_closed()

    class Unclosable(StubChat):
        def close(self) -> None:
            raise AssertionError("an injected client belongs to the caller")

    stub = Unclosable()
    await openai_llm(stub).aclose()  # must not touch the caller's client

    emb = OpenAICompatibleEmbedder(
        EmbeddingSettings(model="m", base_url="http://127.0.0.1:9/v1", dimensions=8)
    )
    await emb.aclose()
    assert emb._client.is_closed()
