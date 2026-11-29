"""Chat-completion provider protocol and the OpenAI-compatible adapter."""

from collections.abc import Sequence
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


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def model(self) -> str: ...

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion: ...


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

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self._s.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._s.temperature,
            self._s.max_tokens_param: self._s.max_output_tokens,
        }
        if self._s.seed is not None:
            kwargs["seed"] = self._s.seed
        try:
            resp: ChatCompletion = await self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as exc:
            raise ProviderError("openai_compatible", f"chat completion failed: {exc}") from exc
        if not resp.choices:
            raise ProviderError("openai_compatible", "response has no choices")
        choice = resp.choices[0]
        usage = resp.usage
        return Completion(
            text=choice.message.content or "",
            usage=TokenUsage(
                model=self.model,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                reported_cost_usd=reported_cost(usage),
            ),
            finish_reason=choice.finish_reason,
        )
