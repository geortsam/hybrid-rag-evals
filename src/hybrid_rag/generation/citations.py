"""Citation verification: turn raw model output into a :class:`GroundedAnswer` or abstain.

1. Split the output into sentences. A citation group that follows a full stop belongs to
   the sentence before it ("...days. [a:c0001]"); a citation-only line attaches to the line
   above it.
2. Classify every bracketed token:
   - ``[doc:chunk]`` (also ``[a:c0001, b:c0002]``) -> VALID if that chunk was in the prompt
     context, else NOT_IN_CONTEXT (hallucinated or stale id);
   - citation-like junk (``[3]``, ``[doc 2]``, ``[billing]``) -> MALFORMED;
   - anything else (``[sic]``, ``[optional]``) is ordinary text.
3. Policy ``drop``: remove invalid citations and every substantive sentence without a valid
   citation. Policy ``reject``: any such problem abstains the whole answer.
4. If nothing survives, abstain - ``model_abstained`` when the model used the abstention
   phrase, otherwise ``citation_verification_failed``.

A citation covers only the sentence it ends. :class:`~hybrid_rag.generation.answerer.
GroundedAnswerer` can ask the model to re-cite uncited sentences; the result goes through
this same check, so a repair never loosens what counts as grounded.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Literal

from hybrid_rag.domain.models import (
    ABSTENTION_MESSAGE,
    CITATION_KEY_PATTERN,
    AbstentionReason,
    AttributedSentence,
    Citation,
    CitationStatus,
    CitationVerification,
    GroundedAnswer,
)

Policy = Literal["drop", "reject"]

_BRACKET = re.compile(r"\[[^\[\]\n]{1,256}\]")
_SENTENCE_END = re.compile(r"[.!?]+[\"')]*(?:\s*\[[^\[\]\n]{1,256}\])*(?=\s|$)")
_LIST_MARKER = re.compile(r"^\s*(?:\d{1,3}[.)]|[a-zA-Z][.)]|[-*+•])\s*$")
_ABBREVIATIONS = frozenset(
    "e.g i.e etc vs approx cf fig no mr mrs ms dr prof inc ltd jr sr st".split()  # noqa: SIM905
)
_WORD = re.compile(r"\w")
_CITATION_LIKE = re.compile(r"^(?:\d+|(?:doc|source|ref|chunk)\b.*)$", re.IGNORECASE)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z ]+", " ", text.lower()).split())


_ABSTAIN = _norm(ABSTENTION_MESSAGE)


def is_abstention(text: str) -> bool:
    return _ABSTAIN in _norm(text)


@dataclass(slots=True)
class _Sentence:
    line: int
    text: str
    valid: list[Citation] = field(default_factory=list)
    substantive: bool = False
    abstention: bool = False


def split_sentences(text: str) -> list[tuple[int, str]]:
    """(line_index, sentence) pairs. Abbreviations and list markers do not end sentences."""
    out: list[tuple[int, str]] = []
    for li, line in enumerate(text.split("\n")):
        if not line.strip():
            continue
        frags: list[str] = []
        pos = 0
        for m in _SENTENCE_END.finditer(line):
            frags.append(line[pos : m.end()])
            pos = m.end()
        if pos < len(line):
            frags.append(line[pos:])
        merged: list[str] = []
        for frag in frags:
            if merged and (_LIST_MARKER.match(merged[-1]) or _ends_with_abbreviation(merged[-1])):
                merged[-1] += frag
            else:
                merged.append(frag)
        out.extend((li, f.strip()) for f in merged if f.strip())
    return out


def _ends_with_abbreviation(fragment: str) -> bool:
    words = fragment.rstrip().split()
    return bool(words) and words[-1].lower().rstrip(".") in _ABBREVIATIONS


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text.strip()


class _Classifier:
    def __init__(self, context_keys: Collection[str]) -> None:
        self.keys = frozenset(context_keys)
        self.doc_ids = frozenset(k.split(":", 1)[0] for k in self.keys)
        self.statuses: dict[str, CitationStatus] = {}
        self.removed: list[str] = []

    def rewrite(self, sentence: _Sentence) -> str:
        def repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            inner = raw[1:-1].strip()
            parts = [p for p in re.split(r"[,;\s]+", inner) if p]
            if parts and all(CITATION_KEY_PATTERN.fullmatch(p) for p in parts):
                kept = []
                for key in parts:
                    if key in self.keys:
                        self.statuses[key] = CitationStatus.VALID
                        doc_id, chunk_id = key.split(":", 1)
                        sentence.valid.append(Citation(doc_id=doc_id, chunk_id=chunk_id))
                        kept.append(f"[{key}]")
                    else:
                        self.statuses[key] = CitationStatus.NOT_IN_CONTEXT
                        self.removed.append(key)
                return "".join(kept)
            if ":" in inner or _CITATION_LIKE.match(inner) or inner in self.doc_ids:
                self.statuses[raw] = CitationStatus.MALFORMED
                self.removed.append(raw)
                return ""
            return raw

        return _tidy(_BRACKET.sub(repl, sentence.text))


def _dedupe(citations: list[Citation]) -> tuple[Citation, ...]:
    return tuple({c.key: c for c in citations}.values())


def _analyse(raw: str, context_keys: Collection[str]) -> tuple[_Classifier, list[_Sentence]]:
    classifier = _Classifier(context_keys)
    sentences: list[_Sentence] = []
    for line, text in split_sentences(raw):
        s = _Sentence(line=line, text=text)
        s.text = classifier.rewrite(s)
        without_cites = _BRACKET.sub("", s.text)
        s.substantive = bool(_WORD.search(without_cites))
        s.abstention = is_abstention(s.text)
        # A citation-only fragment supports the sentence right before it.
        if not s.substantive and s.valid and sentences and not sentences[-1].valid:
            prev = sentences[-1]
            prev.valid.extend(s.valid)
            prev.text = _tidy(f"{prev.text} {''.join(f'[{c.key}]' for c in s.valid)}")
            continue
        sentences.append(s)
    return classifier, sentences


def _is_uncited(s: _Sentence) -> bool:
    return s.substantive and not s.valid and not s.abstention


def uncited_sentences(raw: str, context_keys: Collection[str]) -> list[str]:
    """The substantive sentences :func:`verify_answer` would drop (invalid citations removed).

    Used to ask the model for a repair. Deliberately not part of :class:`CitationVerification`,
    which is returned to API clients: these sentences are unverified text.
    """
    _, sentences = _analyse(raw, context_keys)
    return [s.text for s in sentences if _is_uncited(s)]


def verify_answer(
    raw: str,
    context_keys: Collection[str],
    *,
    policy: Policy = "drop",
    finish_reason: str | None = None,
) -> tuple[GroundedAnswer, CitationVerification]:
    classifier, sentences = _analyse(raw, context_keys)
    kept = [s for s in sentences if s.substantive and s.valid and not s.abstention]
    dropped = sum(1 for s in sentences if _is_uncited(s))
    model_abstained = is_abstention(raw)
    verification = CitationVerification(
        policy=policy,
        statuses=classifier.statuses,
        kept_sentences=len(kept),
        dropped_sentences=dropped,
        removed_citations=tuple(classifier.removed),
        model_abstained=model_abstained,
        finish_reason=finish_reason,
    )

    reason: AbstentionReason | None = None
    if not kept:
        reason = (
            AbstentionReason.MODEL_ABSTAINED
            if model_abstained
            else AbstentionReason.CITATION_VERIFICATION_FAILED
        )
    elif policy == "reject" and (dropped or classifier.removed):
        reason = AbstentionReason.CITATION_VERIFICATION_FAILED
    if reason is not None:
        return abstain(reason), verification

    lines: dict[int, list[str]] = {}
    for s in kept:
        lines.setdefault(s.line, []).append(s.text)
    citations = _dedupe([c for s in kept for c in s.valid])
    answer = GroundedAnswer(
        text="\n".join(" ".join(parts) for _, parts in sorted(lines.items())),
        sentences=tuple(AttributedSentence(text=s.text, citations=_dedupe(s.valid)) for s in kept),
        citations=citations,
        citation_checks={c.key: CitationStatus.VALID for c in citations},
        abstained=False,
    )
    return answer, verification


def abstain(reason: AbstentionReason) -> GroundedAnswer:
    return GroundedAnswer(text=ABSTENTION_MESSAGE, abstained=True, abstention_reason=reason)


@dataclass(frozen=True, slots=True)
class ReleasedSentence:
    """A verified sentence, ready to show while the answer is still being generated.

    ``separator`` goes before the text ("" first, " " on the same line, "\\n" on a new
    one), so joining ``separator + sentence.text`` over every release gives ``answer.text``.
    """

    index: int
    sentence: AttributedSentence
    separator: str


_OPEN_BRACKET = re.compile(r"\[[^\[\]\n]*$")


class SentenceReleaser:
    """Releases sentences of a streaming answer as soon as they pass the citation check.

    A sentence is final once the next substantive sentence has started: until then, a
    citation that follows its full stop (``... days. [a:c0001]``), or a citation-only line
    below it, could still attach to it. Released sentences are exactly the first sentences
    :func:`verify_answer` keeps for the whole text, so a client can show them at once and
    never has to take one back. Under the ``reject`` policy one bad sentence abstains the
    whole answer, so nothing is released before the end.
    """

    def __init__(self, context_keys: Collection[str], *, policy: Policy = "drop") -> None:
        self._keys = frozenset(context_keys)
        self._policy = policy
        self._text = ""
        self._decided = 0  # sentences (from the start) already released or skipped
        self._last_line: int | None = None
        self.released: list[AttributedSentence] = []

    @property
    def text(self) -> str:
        """Everything fed so far: the raw model output."""
        return self._text

    def feed(self, delta: str) -> list[ReleasedSentence]:
        self._text += delta
        if self._policy == "reject":
            return []
        _, sentences = _analyse(self._text, self._keys)
        if len(sentences) < 2 or not _has_started(sentences[-1].text):
            return []
        return self._release(sentences[:-1])

    def finish(self, answer: GroundedAnswer) -> list[ReleasedSentence]:
        """The sentences not yet released, once the output is complete.

        ``answer`` is the :func:`verify_answer` result for the full text; an abstention
        releases nothing more. Afterwards ``released`` equals ``answer.sentences``.
        """
        if answer.abstained:
            return []
        _, sentences = _analyse(self._text, self._keys)
        return self._release(sentences)

    def _release(self, final: list[_Sentence]) -> list[ReleasedSentence]:
        out: list[ReleasedSentence] = []
        for s in final[self._decided :]:
            if not (s.substantive and s.valid and not s.abstention):
                continue
            same_line = s.line == self._last_line
            sep = "" if self._last_line is None else (" " if same_line else "\n")
            sentence = AttributedSentence(text=s.text, citations=_dedupe(s.valid))
            out.append(ReleasedSentence(index=len(self.released), sentence=sentence, separator=sep))
            self.released.append(sentence)
            self._last_line = s.line
        self._decided = max(self._decided, len(final))
        return out


def _has_started(fragment: str) -> bool:
    """True when the last sentence so far has a word outside citations, even unfinished ones."""
    return bool(_WORD.search(_BRACKET.sub("", _OPEN_BRACKET.sub("", fragment))))
