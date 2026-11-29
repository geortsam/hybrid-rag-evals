"""Groundedness / faithfulness scoring of answers against the passages they cite.

``lexical`` (default, deterministic): a sentence is grounded when at least
``support_threshold`` of its content terms appear in its cited passages. Cheap and stable;
it catches unsupported additions and wrong citations, but cannot judge paraphrase or
negation - use ``llm_judge`` for that.

``llm_judge``: a judge model labels each sentence supported/unsupported given only its
cited passages, under an explicit rubric. Use a model from a different family than the
generator. With the eval cassette in record/replay mode the verdicts are reproducible.
Unparseable judge output falls back to the lexical verdict for that answer. How far to trust
the judge is itself measured: ``hybrid-rag eval judge-check`` scores it against
hand-labelled claims.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hybrid_rag.domain.models import CITATION_PATTERN, GroundedAnswer
from hybrid_rag.evals.metrics import lexical_support
from hybrid_rag.providers.llm import ChatMessage, LLMProvider

JUDGE_SYSTEM = """You verify whether claims are supported by evidence passages.

For each numbered claim, answer true only if everything it asserts is stated in, or follows
directly from, the evidence given for that claim:
- Paraphrase and simple arithmetic over numbers in the evidence count as supported.
- A claim that adds any fact the evidence does not state is unsupported, even if it is true.
- A changed number, a flipped condition, or a dropped qualifier ("only on Enterprise") makes
  the claim unsupported.
- Judge each claim only against its own evidence, never against general knowledge.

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


Claim = tuple[str, Sequence[tuple[str, str]]]
"""A claim and its evidence as (source key, passage text) pairs."""


QUESTION_NOTE = (
    "The claims answer this question. Inputs it states, such as counts or amounts, may be "
    "used as given; anything claimed about the product must still be supported by the "
    "evidence."
)


def judge_messages(claims: Sequence[Claim], question: str | None = None) -> list[ChatMessage]:
    parts = [f"{QUESTION_NOTE}\nQuestion: {question}"] if question else []
    for i, (text, evidence) in enumerate(claims, start=1):
        lines = "\n".join(f"  [{key}] {passage}" for key, passage in evidence)
        parts.append(f"Claim {i}: {text}\nEvidence for claim {i}:\n{lines}")
    return [
        ChatMessage(role="system", content=JUDGE_SYSTEM),
        ChatMessage(role="user", content="\n\n".join(parts)),
    ]


def answer_claims(answer: GroundedAnswer, passages: Mapping[str, str]) -> list[Claim]:
    return [
        (s.text, [(c.key, passages.get(c.key, "(missing)")) for c in s.citations])
        for s in answer.sentences
    ]


def judge_prompt(answer: GroundedAnswer, passages: Mapping[str, str]) -> list[ChatMessage]:
    return judge_messages(answer_claims(answer, passages))


async def judge_claims(
    claims: Sequence[Claim], judge: LLMProvider, question: str | None = None
) -> tuple[bool, ...] | None:
    """One verdict per claim, or None if the judge's output could not be parsed."""
    if not claims:
        return ()
    completion = await judge.complete(judge_messages(claims, question))
    return parse_verdicts(completion.text, len(claims))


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
    question: str | None = None,
) -> GroundednessResult:
    if not answer.sentences:
        return GroundednessResult(0.0, (), "llm_judge")
    verdicts = await judge_claims(answer_claims(answer, passages), judge, question)
    if verdicts is None:
        fallback = lexical_groundedness(answer, passages, fallback_threshold)
        return GroundednessResult(fallback.score, fallback.per_sentence, "lexical_fallback")
    return GroundednessResult(_share(verdicts), verdicts, "llm_judge")
