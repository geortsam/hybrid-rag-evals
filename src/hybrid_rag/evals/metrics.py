"""Pure, deterministic metric functions. No I/O, no models.

Definitions (per example, ranks are 1-based over the reranked candidate list):

- A chunk is *relevant* to an evidence span if it is from the same document and covers at
  least ``min_overlap`` (default 50%) of the quote's characters.
- Recall@k = |evidence spans with a relevant chunk in the top k| / |evidence spans|.
  Multi-hop questions therefore need *every* supporting passage to score 1.0.
- RR = 1 / rank of the first relevant chunk (0 if none was retrieved). MRR is its mean.
- Lexical support of a sentence = share of its content terms found in the passages it cites.
"""

import math
from collections.abc import Iterable, Sequence

from hybrid_rag.domain.models import Chunk
from hybrid_rag.evals.schemas import AbstentionMetrics
from hybrid_rag.text import content_terms


def covers(chunk: Chunk, doc_id: str, span: tuple[int, int], min_overlap: float = 0.5) -> bool:
    if chunk.doc_id != doc_id:
        return False
    start, end = span
    overlap = min(chunk.char_end, end) - max(chunk.char_start, start)
    return overlap > 0 and overlap >= min_overlap * (end - start)


def evidence_ranks(
    ranked: Sequence[Chunk], evidence: Sequence[tuple[str, tuple[int, int]]]
) -> list[int | None]:
    """For each evidence span, the first rank whose chunk covers it (None if never)."""
    out: list[int | None] = []
    for doc_id, span in evidence:
        out.append(
            next((i for i, c in enumerate(ranked, start=1) if covers(c, doc_id, span)), None)
        )
    return out


def relevant_ranks(
    ranked: Sequence[Chunk], evidence: Sequence[tuple[str, tuple[int, int]]]
) -> list[int]:
    return [
        i
        for i, c in enumerate(ranked, start=1)
        if any(covers(c, doc_id, span) for doc_id, span in evidence)
    ]


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def reciprocal_rank(first_relevant: int | None) -> float:
    return 0.0 if first_relevant is None else 1.0 / first_relevant


def lexical_support(sentence: str, passages: Iterable[str]) -> float:
    """Share of the sentence's content terms present in any cited passage, in [0, 1]."""
    terms = content_terms(sentence)
    if not terms:
        return 1.0
    available: set[str] = set()
    for p in passages:
        available |= content_terms(p)
    return len(terms & available) / len(terms)


def mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method), q in [0, 100]."""
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def abstention_metrics(pairs: Sequence[tuple[bool, bool]]) -> AbstentionMetrics:
    """``pairs`` are (answerable, abstained). Empty denominators score 1.0 (nothing to miss)."""
    if not pairs:
        return AbstentionMetrics(accuracy=1.0, precision=1.0, recall=1.0, false_abstention_rate=0.0)
    correct = sum(1 for answerable, abstained in pairs if abstained != answerable)
    abstentions = [answerable for answerable, abstained in pairs if abstained]
    unanswerable = [abstained for answerable, abstained in pairs if not answerable]
    answerable = [abstained for ans, abstained in pairs if ans]
    return AbstentionMetrics(
        accuracy=correct / len(pairs),
        precision=(sum(1 for a in abstentions if not a) / len(abstentions)) if abstentions else 1.0,
        recall=(sum(unanswerable) / len(unanswerable)) if unanswerable else 1.0,
        false_abstention_rate=(sum(answerable) / len(answerable)) if answerable else 0.0,
    )
