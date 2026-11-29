"""Pre-generation abstention gate.

Generation is skipped (no LLM call, no cost) when retrieval cannot support an answer:
- no candidates at all;
- top confidence below ``min_rerank_score`` (this also covers a failed reranker, whose
  confidence is pinned to 0 by the retriever);
- fewer than ``min_supporting_chunks`` passages clear the threshold.

Post-generation abstention (model refusal, failed citation checks) lives in
:mod:`hybrid_rag.generation.citations`.
"""

from hybrid_rag.domain.models import AbstentionReason, RetrievalResult


def pre_generation_gate(
    result: RetrievalResult, *, min_score: float, min_supporting: int = 1
) -> AbstentionReason | None:
    if not result.candidates:
        return AbstentionReason.NO_CANDIDATES
    if result.confidence < min_score:
        return AbstentionReason.LOW_RETRIEVAL_CONFIDENCE
    scored = [c.rerank_score for c in result.candidates if c.rerank_score is not None]
    if not scored:
        # No reranker: only the normalised top score exists, and it already passed.
        return None
    if sum(1 for s in scored if s >= min_score) < min_supporting:
        return AbstentionReason.LOW_RETRIEVAL_CONFIDENCE
    return None
