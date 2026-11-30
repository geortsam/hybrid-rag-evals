"""Chat-completion provider protocol and the OpenAI-compatible adapter.

Streaming is optional. A provider that can stream implements ``stream()``: it yields text
deltas as they arrive and then, exactly once and last, the :class:`Completion` with usage
and finish reason. :func:`stream_completion` streams from such providers and falls back to
one ``complete()`` call for the rest, so callers never need to know which kind they have.
"""

import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import openai
from openai import AsyncOpenAI

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion

from hybrid_rag.config import LLMSettings
from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import ProviderError, reported_cost
from hybrid_rag.providers.openai_compat import make_client

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    usage: TokenUsage
    finish_reason: str | None  # normalised: "stop" | "length" | provider-specific


StreamItem = str | Completion
"""A text delta, or (last, exactly once) the complete result."""


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def model(self) -> str: ...

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion: ...


@runtime_checkable
class StreamingLLM(Protocol):
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]: ...


async def stream_completion(
    llm: LLMProvider, messages: Sequence[ChatMessage]
) -> AsyncGenerator[StreamItem, None]:
    """Stream from providers that can; answer the rest in one piece. Ends with a Completion."""
    if isinstance(llm, StreamingLLM):
        async with aclosing(llm.stream(messages)) as items:
            async for item in items:
                yield item
        return
    completion = await llm.complete(messages)
    if completion.text:
        yield completion.text
    yield completion


_PIECE = re.compile(r"\s*\S+|\s+")


def text_pieces(text: str, words: int = 1) -> list[str]:
    """Split text into stream-sized pieces (``words`` words each) that join back exactly.

    Used by the offline models and cassette replay to stream text that was produced whole.
    """
    tokens = _PIECE.findall(text)
    return ["".join(tokens[i : i + words]) for i in range(0, len(tokens), max(1, words))]


async def replay_stream(completion: Completion, words: int = 1) -> AsyncGenerator[StreamItem, None]:
    """Stream a finished completion in word pieces, then the completion itself."""
    for piece in text_pieces(completion.text, words):
        yield piece
    yield completion


class OpenAICompatibleLLM:
    def __init__(self, settings: LLMSettings, client: AsyncOpenAI | None = None) -> None:
        self._s = settings
        key = settings.api_key.get_secret_value() if settings.api_key else None
        self._owns_client = client is None
        self._client = client or make_client(
            settings.base_url, key, settings.timeout_s, settings.max_retries
        )

    @property
    def model(self) -> str:
        return self._s.model

    async def aclose(self) -> None:
        """Close the HTTP client, but only one this adapter created itself."""
        if self._owns_client:
            await self._client.close()

    def _kwargs(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._s.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._s.temperature,
            self._s.max_tokens_param: self._s.max_output_tokens,
        }
        if self._s.seed is not None:
            kwargs["seed"] = self._s.seed
        return kwargs

    def _usage(self, usage: Any) -> TokenUsage:
        return TokenUsage(
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reported_cost_usd=reported_cost(usage),
        )

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        try:
            resp: ChatCompletion = await self._client.chat.completions.create(
                **self._kwargs(messages)
            )
        except openai.OpenAIError as exc:
            raise ProviderError("openai_compatible", f"chat completion failed: {exc}") from exc
        if not resp.choices:
            raise ProviderError("openai_compatible", "response has no choices")
        choice = resp.choices[0]
        return Completion(
            text=choice.message.content or "",
            usage=self._usage(resp.usage),
            finish_reason=choice.finish_reason,
        )

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        kwargs = {**self._kwargs(messages), "stream": True}
        if self._s.stream_usage:
            # Usage arrives on a final chunk with no choices (OpenAI, OpenRouter, vLLM).
            kwargs["stream_options"] = {"include_usage": True}
        parts: list[str] = []
        finish: str | None = None
        usage: Any = None
        try:
            chunks = await self._client.chat.completions.create(**kwargs)
            # Closing the stream when the consumer stops early (client disconnect) closes
            # the HTTP response, which is how the server learns to stop generating.
            async with chunks:
                async for chunk in chunks:
                    if getattr(chunk, "usage", None) is not None:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        delta = choice.delta.content if choice.delta else None
                        if delta:
                            parts.append(delta)
                            yield delta
                        if choice.finish_reason:
                            finish = choice.finish_reason
        except openai.OpenAIError as exc:
            raise ProviderError("openai_compatible", f"chat stream failed: {exc}") from exc
        yield Completion(text="".join(parts), usage=self._usage(usage), finish_reason=finish)
