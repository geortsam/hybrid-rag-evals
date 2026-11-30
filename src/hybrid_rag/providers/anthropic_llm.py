"""Native Anthropic Messages API adapter (optional extra: ``hybrid-rag[anthropic]``).

The system prompt goes in the top-level ``system`` field. Sampling parameters are not
sent: current Anthropic models and SDKs no longer accept ``temperature``.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Any

from hybrid_rag.config import LLMSettings
from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import ChatMessage, Completion, StreamItem

_STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


class AnthropicLLM:
    def __init__(self, settings: LLMSettings, client: Any | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "HRAG_LLM__KIND=anthropic needs `pip install hybrid-rag[anthropic]`"
            ) from exc
        self._anthropic = anthropic
        self._s = settings
        self._owns_client = client is None
        self._client = client or anthropic.AsyncAnthropic(
            api_key=settings.api_key.get_secret_value() if settings.api_key else None,
            base_url=settings.base_url,
            timeout=settings.timeout_s,
            max_retries=settings.max_retries,
        )

    @property
    def model(self) -> str:
        return self._s.model

    async def aclose(self) -> None:
        """Close the HTTP client, but only one this adapter created itself."""
        if self._owns_client:
            await self._client.close()

    def _kwargs(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        kwargs: dict[str, Any] = {
            "model": self._s.model,
            "max_tokens": self._s.max_output_tokens,
            "messages": turns,
        }
        if system:
            kwargs["system"] = system
        return kwargs

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        try:
            resp = await self._client.messages.create(**self._kwargs(messages))
        except self._anthropic.AnthropicError as exc:
            raise ProviderError("anthropic", f"messages.create failed: {exc}") from exc
        return self._completion(resp)

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        try:
            async with self._client.messages.stream(**self._kwargs(messages)) as events:
                async for text in events.text_stream:
                    yield text
                final = await events.get_final_message()
        except self._anthropic.AnthropicError as exc:
            raise ProviderError("anthropic", f"messages.stream failed: {exc}") from exc
        yield self._completion(final)

    def _completion(self, resp: Any) -> Completion:
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return Completion(
            text=text,
            usage=TokenUsage(
                model=self.model,
                prompt_tokens=resp.usage.input_tokens,
                completion_tokens=resp.usage.output_tokens,
            ),
            finish_reason=_STOP_REASONS.get(resp.stop_reason or "", resp.stop_reason),
        )
