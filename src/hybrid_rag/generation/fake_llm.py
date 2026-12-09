"""Deterministic LLM stand-ins for tests, CI and fully offline demos (``HRAG_LLM__KIND=fake``).

``ExtractiveLLM`` behaves like a well-instructed grounded model: it reads the sources out of
the prompt, quotes the sentences that best overlap the question, cites them, and uses the
exact abstention phrase when nothing overlaps enough.
"""

import json
import re
from collections.abc import AsyncGenerator, Callable, Sequence

from hybrid_rag.domain.models import ABSTENTION_MESSAGE, TokenUsage
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import (
    ChatMessage,
    Completion,
    StreamItem,
    replay_stream,
    text_pieces,
)
from hybrid_rag.retrieval.condense import CONDENSE_MARKER
from hybrid_rag.retrieval.decompose import DECOMPOSE_MARKER
from hybrid_rag.text import content_terms, word_tokens

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_AND_CLAUSE = re.compile(r",\s+and\s+", re.IGNORECASE)


def split_question(question: str) -> list[str]:
    """A rule-based stand-in for model decomposition: sentences, then ", and" clauses.
    Fragments with fewer than two content words stay with the question."""
    parts = [
        clause.strip()
        for sentence in _SENTENCE.split(question.strip())
        for clause in _AND_CLAUSE.split(sentence)
    ]
    parts = [p for p in parts if len(content_terms(p)) >= 2]
    return parts if len(parts) > 1 else [question]


def condense_follow_up(conversation: str) -> str:
    """A rule-based stand-in for rewriting a follow-up: one with fewer than three content
    words is read as referring to the last question, and gets that question's words."""
    lines = conversation.splitlines()
    follow_up = next(ln for ln in reversed(lines) if ln.startswith("Follow-up: "))
    follow_up = follow_up.removeprefix("Follow-up: ")
    asked = [ln.removeprefix("User: ") for ln in lines if ln.startswith("User: ")]
    if len(content_terms(follow_up)) >= 3 or not asked:
        return follow_up
    return f"{follow_up.rstrip('?. ')}: {asked[-1]}"


def _usage(model: str, messages: Sequence[ChatMessage], text: str) -> TokenUsage:
    prompt = sum(len(word_tokens(m.content)) for m in messages)
    return TokenUsage(model=model, prompt_tokens=prompt, completion_tokens=len(word_tokens(text)))


class ExtractiveLLM:
    def __init__(
        self, *, max_sentences: int = 2, min_overlap: float = 0.5, model: str = "fake-extractive"
    ) -> None:
        self._max = max_sentences
        self._min_overlap = min_overlap
        self._model = model
        self.calls = 0

    @property
    def model(self) -> str:
        return self._model

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        self.calls += 1
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        if messages and messages[0].content.startswith(DECOMPOSE_MARKER):
            text = json.dumps(split_question(user.removeprefix("Question: ")))
            return Completion(
                text=text, usage=_usage(self._model, messages, text), finish_reason="stop"
            )
        if messages and messages[0].content.startswith(CONDENSE_MARKER):
            text = condense_follow_up(user)
            return Completion(
                text=text, usage=_usage(self._model, messages, text), finish_reason="stop"
            )
        question, sources = parse_user_message(user)
        q = content_terms(question)
        scored: list[tuple[float, int, str, str]] = []
        order = 0
        for key, text in sources:
            for line in text.split("\n"):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                for sent in _SENTENCE.split(line.strip()):
                    overlap = len(q & content_terms(sent)) / len(q) if q else 0.0
                    scored.append((overlap, order, key, sent.strip()))
                    order += 1
        best = sorted((s for s in scored if s[0] >= self._min_overlap), key=lambda s: (-s[0], s[1]))
        picked: list[tuple[str, str]] = []
        for _, _, key, sent in best:
            if sent not in {p[1] for p in picked}:
                picked.append((key, sent))
            if len(picked) == self._max:
                break
        text = (
            " ".join(f"{sent.rstrip('.!?')} [{key}]." for key, sent in picked)
            if picked
            else ABSTENTION_MESSAGE
        )
        usage = _usage(self._model, messages, text)
        return Completion(text=text, usage=usage, finish_reason="stop")

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        async for item in replay_stream(await self.complete(messages)):
            yield item


class ScriptedLLM:
    """Returns canned outputs (or a function of the prompt); can simulate outages."""

    def __init__(
        self,
        responses: Sequence[str] | Callable[[Sequence[ChatMessage]], str],
        *,
        model: str = "fake-scripted",
        finish_reason: str = "stop",
        stream_words: int = 1,
    ) -> None:
        self._responses = responses
        self._model = model
        self._finish = finish_reason
        self._stream_words = stream_words
        self.calls: list[Sequence[ChatMessage]] = []
        self.fail_with: Exception | None = None
        # Raised halfway through a streamed answer, after some text has gone out.
        self.fail_mid_stream: Exception | None = None
        self.open_streams = 0  # streams started and not yet closed

    @property
    def model(self) -> str:
        return self._model

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        self.calls.append(messages)
        if self.fail_with is not None:
            raise self.fail_with
        if callable(self._responses):
            text = self._responses(messages)
        else:
            if len(self.calls) > len(self._responses):
                raise ProviderError("fake", "scripted responses exhausted")
            text = self._responses[len(self.calls) - 1]
        return Completion(
            text=text, usage=_usage(self._model, messages, text), finish_reason=self._finish
        )

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        completion = await self.complete(messages)
        pieces = text_pieces(completion.text, self._stream_words)
        self.open_streams += 1
        try:
            for i, piece in enumerate(pieces):
                if self.fail_mid_stream is not None and i == len(pieces) // 2:
                    raise self.fail_mid_stream
                yield piece
            yield completion
        finally:
            self.open_streams -= 1
