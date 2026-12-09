"""Turn a follow-up question into one that stands on its own.

Every answer comes from a fresh search, and a follow-up like "how much is the cheaper one?"
finds nothing useful on its own. When a request carries the earlier turns of a
conversation, the model first rewrites the follow-up into a standalone question ("How much
does the Business plan cost?"), and that question is what gets searched, split and answered.

The earlier answers are only used to understand the follow-up. The answer itself is
grounded in sources exactly as before: the prompt holds the standalone question and the
retrieved passages, never the conversation, so nothing from an earlier answer can be
repeated as fact without a source behind it.

Best-effort, like question splitting: on any failure, or an empty or overlong reply, the
question is used as asked.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from hybrid_rag.domain.models import CITATION_PATTERN, Stage
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import ChatMessage, LLMProvider

log = get_logger("hybrid_rag.condense")

CONDENSE_MARKER = "You rewrite follow-up questions for a search system."

# Examples come from an unrelated product, so they cannot leak golden-set answers.
CONDENSE_SYSTEM = f"""{CONDENSE_MARKER}
Given a conversation and a follow-up question, rewrite the follow-up so that it can be
understood without the conversation: replace words that refer back ("it", "that plan",
"the second one", "and in the EU?") with what they refer to, and keep the user's specific
terms (error codes, plan names, numbers). If the follow-up already stands on its own,
return it unchanged. Never answer it. Return only the question, on one line.

Conversation:
User: Which plans include single sign-on?
Assistant: Single sign-on is included in the Business and Enterprise plans.
Follow-up: how much is the cheaper one?
How much does the Business plan cost?

Conversation:
User: What does error E-17 mean?
Assistant: E-17 means the nightly export timed out.
Follow-up: How long are invoices kept?
How long are invoices kept?"""

_ANSWER_CHARS = 600  # of each earlier answer: enough to resolve a reference
_MAX_QUESTION_CHARS = 4000
_PREFIX = re.compile(r"^(?:follow-up|question|standalone question)\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Turn:
    """An earlier question and the answer that was shown for it."""

    question: str
    answer: str


def _clip(text: str, limit: int) -> str:
    text = " ".join(CITATION_PATTERN.sub("", text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def condense_messages(question: str, history: Sequence[Turn]) -> list[ChatMessage]:
    lines = ["Conversation:"]
    for turn in history:
        lines.append(f"User: {_clip(turn.question, _MAX_QUESTION_CHARS)}")
        lines.append(f"Assistant: {_clip(turn.answer, _ANSWER_CHARS)}")
    lines.append(f"Follow-up: {' '.join(question.split())}")
    return [ChatMessage("system", CONDENSE_SYSTEM), ChatMessage("user", "\n".join(lines))]


def parse_standalone(text: str) -> str | None:
    """The rewritten question in the model's reply, or None if there is no usable one."""
    line = next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), "")
    line = _PREFIX.sub("", line).strip().strip('"“”').strip()
    if not line or len(line) > _MAX_QUESTION_CHARS:
        return None
    return line


class QuestionCondenser:
    def __init__(self, llm: LLMProvider, *, max_turns: int = 4) -> None:
        self._llm = llm
        self._max_turns = max_turns

    async def standalone(self, question: str, history: Sequence[Turn], trace: TraceRecorder) -> str:
        """``question`` rewritten to stand on its own; as asked when there is no history."""
        if not history:
            return question
        messages = condense_messages(question, history[-self._max_turns :])
        try:
            with trace.stage(Stage.CONDENSE):
                completion = await self._llm.complete(messages)
        except ProviderError as exc:
            log.warning("condense.failed", error=str(exc))
            return question
        trace.add_usage(completion.usage)
        return parse_standalone(completion.text) or question
