"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    rrf(d) = sum_s  w_s / (k + rank_s(d))        rank is 1-based

RRF only uses ranks, so it fuses BM25 scores (unbounded) and cosine similarities
(bounded) without any score calibration. Pure and generic over the item key type.
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)


@dataclass(frozen=True, slots=True)
class Fused(Generic[K]):
    key: K
    score: float
    ranks: Mapping[str, int] = field(default_factory=dict)  # source -> 1-based rank


def max_rrf_score(k: int, weights: Mapping[str, float]) -> float:
    """Score of an item ranked first by every source; used to normalise RRF to [0, 1]."""
    return sum(weights.values()) / (k + 1)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[K]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[Fused[K]]:
    """Fuse ranked lists keyed by source name.

    - Duplicates within one list count once, at their best (first) rank.
    - Deterministic order: score desc, then best rank asc, then number of sources desc,
      then source-order of first appearance (no reliance on key ordering).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    weights = dict(weights or {})
    unknown = set(weights) - set(rankings)
    if unknown:
        raise ValueError(f"weights given for unknown sources: {sorted(unknown)}")
    if any(w <= 0 for w in weights.values()):
        raise ValueError("weights must be positive")

    scores: dict[K, float] = {}
    ranks: dict[K, dict[str, int]] = {}
    first_seen: dict[K, int] = {}
    for source, items in rankings.items():
        w = weights.get(source, 1.0)
        rank = 0
        for item in items:
            if source in ranks.get(item, {}):
                continue
            rank += 1
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
            ranks.setdefault(item, {})[source] = rank
            first_seen.setdefault(item, len(first_seen))

    ordered = sorted(
        scores,
        key=lambda it: (
            -scores[it],
            min(ranks[it].values()),
            -len(ranks[it]),
            first_seen[it],
        ),
    )
    return [Fused(key=it, score=scores[it], ranks=dict(ranks[it])) for it in ordered]
