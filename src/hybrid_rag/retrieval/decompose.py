"""Split a question that needs several facts into separate searches.

A cross-encoder scores each passage against the *whole* question. When a question has two
parts ("My requests fail with ORB-4012. Who can create a replacement token?"), the part
with the stronger match dominates, and the passage for the other part can fall out of the
context: in that example it ranked 12th, and 1st when scored against its own part. Asking
the model for the parts and searching each one separately fixes that.

Decomposition is best-effort: on any failure, or when the model returns one part, the
question is searched whole, exactly as without decomposition.
"""

import json
import re
from collections.abc import Sequence

from hybrid_rag.domain.models import Stage
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import ProviderError
from hybrid_rag.providers.llm import ChatMessage, LLMProvider

log = get_logger("hybrid_rag.decompose")

DECOMPOSE_MARKER = "You plan searches for a question-answering system."

# Examples come from an unrelated product, so they cannot leak golden-set answers.
DECOMPOSE_SYSTEM = f"""{DECOMPOSE_MARKER}
A question may need facts that live in different documents. List the separate searches
needed to answer it, one per fact, as a JSON array of 1 to 3 short, standalone queries.
Keep the user's specific terms (error codes, plan names, numbers, places). If the question
asks for one fact, return an array with just the question. Return only the JSON array.

Question: Our nightly export failed with E-17. Which role can restart it?
["What does error E-17 mean?", "Which role can restart an export?"]

Question: Is the audit log available on the Basic plan for workspaces in the EU region?
["Which plans include the audit log?", "Which features are available for EU workspaces?"]

Question: How long are invoices kept?
["How long are invoices kept?"]"""

_ARRAY = re.compile(r"\[.*\]", re.DOTALL)
_MAX_PART_CHARS = 300


def decompose_messages(question: str) -> list[ChatMessage]:
    return [
        ChatMessage("system", DECOMPOSE_SYSTEM),
        ChatMessage("user", f"Question: {question}"),
    ]


def parse_parts(text: str, max_parts: int) -> list[str]:
    """The queries in the model's reply: deduplicated, trimmed, at most ``max_parts``.
    Anything unparseable gives an empty list."""
    match = _ARRAY.search(text)
    if match is None:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    parts: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        part = " ".join(item.split())[:_MAX_PART_CHARS]
        if part and part.lower() not in seen:
            seen.add(part.lower())
            parts.append(part)
    return parts[:max_parts]


class QueryDecomposer:
    def __init__(self, llm: LLMProvider, *, max_parts: int = 3) -> None:
        self._llm = llm
        self._max = max_parts

    async def parts(self, question: str, trace: TraceRecorder) -> Sequence[str]:
        """The separate searches ``question`` needs. One part means: search it whole, and the
        part is then the original question, not the model's rewording of it."""
        try:
            with trace.stage(Stage.DECOMPOSE):
                completion = await self._llm.complete(decompose_messages(question))
        except ProviderError as exc:
            log.warning("decompose.failed", error=str(exc))
            return [question]
        trace.add_usage(completion.usage)
        parts = parse_parts(completion.text, self._max)
        return parts if len(parts) > 1 else [question]
