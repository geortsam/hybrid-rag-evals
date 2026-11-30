from contextlib import aclosing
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
from hybrid_rag.providers.llm import (
    ChatMessage,
    Completion,
    LLMProvider,
    OpenAICompatibleLLM,
    stream_completion,
    text_pieces,
)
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


# ------------------------------------------------------------------ streaming ---


def _chunk(content: str | None, finish: str | None = None, usage: Any = None) -> Any:
    choices = (
        []
        if content is None and finish is None
        else [SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)]
    )
    return SimpleNamespace(choices=choices, usage=usage)


class StubChunks:
    """An openai AsyncStream stand-in: async-iterable and an async context manager."""

    def __init__(self, chunks: list[Any], fail_after: int | None = None) -> None:
        self.chunks = chunks
        self.fail_after = fail_after
        self.closed = False

    async def __aenter__(self) -> "StubChunks":
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    async def __aiter__(self) -> Any:
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise openai.OpenAIError("stream reset")
            yield chunk


class StreamingStubChat(StubChat):
    def __init__(self, chunks: StubChunks) -> None:
        super().__init__()
        self.stream = chunks

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.stream


async def test_openai_stream_yields_deltas_then_the_completion() -> None:
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3, cost=0.001)
    chunks = StubChunks(
        [_chunk("Hel"), _chunk("lo"), _chunk(None), _chunk("!", "stop"), _chunk(None, usage=usage)]
    )
    stub = StreamingStubChat(chunks)
    items = [i async for i in openai_llm(stub).stream(MESSAGES)]
    assert items[:3] == ["Hel", "lo", "!"]
    final = items[-1]
    assert isinstance(final, Completion) and len(items) == 4
    assert final.text == "Hello!" and final.finish_reason == "stop"
    assert (final.usage.prompt_tokens, final.usage.completion_tokens) == (10, 3)
    assert final.usage.reported_cost_usd == 0.001
    assert stub.kwargs["stream"] is True
    assert stub.kwargs["stream_options"] == {"include_usage": True}
    assert chunks.closed


async def test_openai_stream_usage_option_can_be_turned_off() -> None:
    stub = StreamingStubChat(StubChunks([_chunk("x", "stop")]))
    items = [i async for i in openai_llm(stub, stream_usage=False).stream(MESSAGES)]
    assert "stream_options" not in stub.kwargs
    final = items[-1]
    assert isinstance(final, Completion) and final.usage.completion_tokens == 0


async def test_openai_stream_errors_and_early_close() -> None:
    failing = StubChunks([_chunk("a"), _chunk("b")], fail_after=1)
    with pytest.raises(ProviderError, match="stream reset"):
        _ = [i async for i in openai_llm(StreamingStubChat(failing)).stream(MESSAGES)]
    assert failing.closed

    chunks = StubChunks([_chunk("a"), _chunk("b"), _chunk("c")])
    async with aclosing(openai_llm(StreamingStubChat(chunks)).stream(MESSAGES)) as items:
        assert await anext(items) == "a"
    assert chunks.closed  # the HTTP response is closed, so the server stops generating


class StubAnthropicStream:
    def __init__(self, texts: list[str], error: Exception | None = None) -> None:
        self.texts = texts
        self.error = error
        self.kwargs: dict[str, Any] = {}
        self.closed = False

    def stream(self, **kwargs: Any) -> "StubAnthropicStream":
        self.kwargs = kwargs
        return self

    async def __aenter__(self) -> "StubAnthropicStream":
        if self.error:
            raise self.error
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    @property
    async def text_stream(self) -> Any:  # an async iterator attribute, as in the SDK
        for t in self.texts:
            yield t

    async def get_final_message(self) -> Any:
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="".join(self.texts))],
            usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            stop_reason="end_turn",
        )


async def test_anthropic_stream_yields_text_then_the_final_message() -> None:
    anthropic = pytest.importorskip("anthropic")
    from hybrid_rag.providers.anthropic_llm import AnthropicLLM

    stub = StubAnthropicStream(["Answer ", "[a:c0001]."])
    llm = AnthropicLLM(
        LLMSettings(kind="anthropic", model="claude-x"), client=SimpleNamespace(messages=stub)
    )
    items = [i async for i in llm.stream(MESSAGES)]
    assert items[:2] == ["Answer ", "[a:c0001]."]
    final = items[-1]
    assert isinstance(final, Completion)
    assert final.text == "Answer [a:c0001]." and final.finish_reason == "stop"
    assert (final.usage.prompt_tokens, final.usage.completion_tokens) == (5, 2)
    assert stub.kwargs["system"] == "rules" and stub.closed

    failing = StubAnthropicStream([], error=anthropic.AnthropicError("overloaded"))
    llm = AnthropicLLM(
        LLMSettings(kind="anthropic", model="claude-x"), client=SimpleNamespace(messages=failing)
    )
    with pytest.raises(ProviderError, match="overloaded"):
        _ = [i async for i in llm.stream(MESSAGES)]


async def test_stream_completion_falls_back_to_one_piece() -> None:
    class Plain:
        model = "plain"

        async def complete(self, messages: Any) -> Completion:
            return await ScriptedLLM(["whole answer"]).complete(messages)

    items = [i async for i in stream_completion(Plain(), MESSAGES)]
    assert items[0] == "whole answer" and isinstance(items[1], Completion)


def test_text_pieces_join_back_exactly() -> None:
    text = "A b  c\n\nd [x:c0001]. "
    assert "".join(text_pieces(text)) == text
    assert "".join(text_pieces(text, words=3)) == text
    assert text_pieces("") == []
