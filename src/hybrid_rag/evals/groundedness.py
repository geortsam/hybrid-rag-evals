"""Groundedness / faithfulness scoring of answers against the passages they cite.

``lexical`` (default, deterministic): a sentence is grounded when at least
``support_threshold`` of its content terms appear in its cited passages. Cheap and stable;
it catches unsupported additions and wrong citations, but cannot judge paraphrase or
negation - use ``llm_judge`` for that.

``llm_judge``: the configured LLM labels each sentence SUPPORTED/UNSUPPORTED given only its
cited passages. With the eval cassette in record/replay mode the verdicts are reproducible.
Unparseable judge output falls back to the lexical verdict for that answer.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hybrid_rag.domain.models import CITATION_PATTERN, GroundedAnswer
from hybrid_rag.evals.metrics import lexical_support
from hybrid_rag.providers.llm import ChatMessage, LLMProvider

JUDGE_SYSTEM = """You verify whether claims are supported by evidence.
For each numbered claim, decide if the evidence passages given for it fully support it.
Respond with only a JSON array of booleans, one per claim, in order. No prose."""

_JSON_ARRAY = re.compile(r"\[[\s\S]*?\]")


@dataclass(frozen=True, slots=True)
class GroundednessResult:
    score: float  # share of sentences judged grounded
    per_sentence: tuple[bool, ...]
    method: str


def lexical_groundedness(
    answer: GroundedAnswer, passages: Mapping[str, str], threshold: float
) -> GroundednessResult:
    verdicts = tuple(
        lexical_support(
            # The citation tokens themselves are not claims; never score them.
            CITATION_PATTERN.sub(" ", s.text),
            [passages[c.key] for c in s.citations if c.key in passages],
        )
        >= threshold
        for s in answer.sentences
    )
    return GroundednessResult(_share(verdicts), verdicts, "lexical")


def _share(verdicts: Sequence[bool]) -> float:
    return sum(verdicts) / len(verdicts) if verdicts else 0.0


def judge_prompt(answer: GroundedAnswer, passages: Mapping[str, str]) -> list[ChatMessage]:
    parts = []
    for i, s in enumerate(answer.sentences, start=1):
        evidence = "\n".join(f"  [{c.key}] {passages.get(c.key, '(missing)')}" for c in s.citations)
        parts.append(f"Claim {i}: {s.text}\nEvidence for claim {i}:\n{evidence}")
    return [
        ChatMessage(role="system", content=JUDGE_SYSTEM),
        ChatMessage(role="user", content="\n\n".join(parts)),
    ]


def parse_verdicts(text: str, n: int) -> tuple[bool, ...] | None:
    m = _JSON_ARRAY.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or len(data) != n or not all(isinstance(x, bool) for x in data):
        return None
    return tuple(data)


async def judge_groundedness(
    answer: GroundedAnswer,
    passages: Mapping[str, str],
    judge: LLMProvider,
    fallback_threshold: float,
) -> GroundednessResult:
    if not answer.sentences:
        return GroundednessResult(0.0, (), "llm_judge")
    completion = await judge.complete(judge_prompt(answer, passages))
    verdicts = parse_verdicts(completion.text, len(answer.sentences))
    if verdicts is None:
        fallback = lexical_groundedness(answer, passages, fallback_threshold)
        return GroundednessResult(fallback.score, fallback.per_sentence, "lexical_fallback")
    return GroundednessResult(_share(verdicts), verdicts, "llm_judge")
