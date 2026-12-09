"""Hybrid retriever.

    question ──► embed ─► dense top-k ──┐
             └─────────► BM25 top-k ────┴─► RRF ─► top-m ─► cross-encoder ─► top-n

The dense branch (embed + ANN) and the lexical branch run concurrently. Failure policy:
- one retriever's *provider* fails -> continue with the other, mark ``degraded``;
- both fail -> raise;
- reranker fails -> keep RRF order but set confidence to 0 so the answer layer abstains
  (fail closed: an uncalibrated score must never green-light generation).

The dense branch searches the active embedding space with that space's model, so a model
switch takes effect on the next query (see :mod:`hybrid_rag.spaces`).
"""

import asyncio
from collections.abc import Sequence
from typing import Protocol

from hybrid_rag.config import RetrievalSettings
from hybrid_rag.domain.models import (
    RetrievalComponent,
    RetrievalQuery,
    RetrievalResult,
    ScoredChunk,
    Stage,
)
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.providers.base import EmbeddingProvider, ProviderError, Reranker
from hybrid_rag.retrieval.fusion import Fused, max_rrf_score, reciprocal_rank_fusion
from hybrid_rag.spaces.router import SpaceRouter
from hybrid_rag.storage.base import ChunkStore, SearchHit

DENSE = "dense"
LEXICAL = "lexical"


class RetrievalError(RuntimeError):
    pass


class Retriever(Protocol):
    async def retrieve(
        self, query: RetrievalQuery, trace: TraceRecorder | None = None
    ) -> RetrievalResult: ...

    async def retrieve_parts(
        self,
        query: RetrievalQuery,
        parts: Sequence[str],
        trace: TraceRecorder | None = None,
        *,
        slots: Sequence[int] | None = None,
    ) -> RetrievalResult: ...


def interleave_parts(
    query: RetrievalQuery,
    parts: Sequence[str],
    results: Sequence[RetrievalResult],
    top_n: int,
    *,
    slots: Sequence[int] | None = None,
) -> RetrievalResult:
    """Merge per-part rankings in rounds, skipping repeats. The first round takes each
    ranking's best passage, so every part's best sits in the top ``len(results)`` whatever
    the context size and however strongly another part matches. Later rounds take
    ``slots[i]`` new passages from ranking ``i`` (default 1 each).

    Rerank scores stay relative to the part that found the passage. Confidence is the best
    part's: one well-supported part is enough to attempt an answer, and the model says what
    the sources do not cover.
    """
    queues = [list(r.candidates) for r in results]
    per_round = list(slots) if slots is not None else [1] * len(results)
    merged: list[ScoredChunk] = []
    seen: set[str] = set()
    first_round = True
    while len(merged) < top_n and any(queues):
        for index, queue in enumerate(queues):
            quota = 1 if first_round else per_round[index]
            taken = 0
            while queue and taken < quota and len(merged) < top_n:
                candidate = queue.pop(0)
                if candidate.chunk.key not in seen:
                    seen.add(candidate.chunk.key)
                    merged.append(
                        candidate.model_copy(
                            update={"final_rank": len(merged) + 1, "subquery": index}
                        )
                    )
                    taken += 1
        first_round = False
    degraded: list[RetrievalComponent] = []
    for r in results:
        degraded.extend(d for d in r.degraded if d not in degraded)
    return RetrievalResult(
        query=query,
        candidates=tuple(merged),
        confidence=max((r.confidence for r in results), default=0.0),
        degraded=tuple(degraded),
        subqueries=tuple(parts),
    )


class HybridRetriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: EmbeddingProvider | SpaceRouter,
        reranker: Reranker | None,
        settings: RetrievalSettings,
    ) -> None:
        """``embedder``: a router over the configured models, or one embedder."""
        self._store = store
        self._spaces = (
            embedder if isinstance(embedder, SpaceRouter) else SpaceRouter.single(store, embedder)
        )
        self._reranker = reranker
        self._s = settings

    @property
    def weights(self) -> dict[str, float]:
        return {DENSE: self._s.dense_weight, LEXICAL: self._s.lexical_weight}

    async def _dense(self, query: RetrievalQuery, trace: TraceRecorder) -> list[SearchHit]:
        space, embedder = await self._spaces.active()
        with trace.stage(Stage.EMBED_QUERY):
            emb = await embedder.embed_query(query.text)
        trace.add_usage(emb.usage)
        with trace.stage(Stage.RETRIEVE_DENSE):
            return await self._store.dense_search(
                emb.vectors[0],
                self._s.dense_k,
                query.filters,
                space_id=space.space_id,
                tenant=query.tenant,
            )

    async def _lexical(self, query: RetrievalQuery, trace: TraceRecorder) -> list[SearchHit]:
        with trace.stage(Stage.RETRIEVE_LEXICAL):
            return await self._store.lexical_search(
                query.text, self._s.lexical_k, query.filters, tenant=query.tenant
            )

    async def retrieve(
        self, query: RetrievalQuery, trace: TraceRecorder | None = None
    ) -> RetrievalResult:
        trace = trace or TraceRecorder()
        top_n = query.top_n or self._s.rerank_top_n
        degraded: list[RetrievalComponent] = []

        dense_res, lexical_res = await asyncio.gather(
            self._dense(query, trace), self._lexical(query, trace), return_exceptions=True
        )
        for res in (dense_res, lexical_res):
            if isinstance(res, BaseException) and not isinstance(res, ProviderError):
                raise res  # programming/storage errors are not degradable
        if isinstance(dense_res, BaseException) and isinstance(lexical_res, BaseException):
            raise RetrievalError("both dense and lexical retrieval failed") from dense_res
        dense: list[SearchHit] = []
        lexical: list[SearchHit] = []
        if isinstance(dense_res, BaseException):
            degraded.append("dense")
        else:
            dense = dense_res
        if isinstance(lexical_res, BaseException):
            degraded.append("lexical")
        else:
            lexical = lexical_res

        with trace.stage(Stage.FUSE):
            by_key = {h.chunk.key: h for h in (*dense, *lexical)}
            dense_score = {h.chunk.key: h.score for h in dense}
            lexical_score = {h.chunk.key: h.score for h in lexical}
            fused = reciprocal_rank_fusion(
                {DENSE: [h.chunk.key for h in dense], LEXICAL: [h.chunk.key for h in lexical]},
                k=self._s.rrf_k,
                weights=self.weights,
            )[: self._s.rerank_candidates]

        rerank_scores: list[float] | None = None
        if self._reranker is not None and fused:
            try:
                with trace.stage(Stage.RERANK):
                    reranked = await self._reranker.score(
                        query.text, [by_key[f.key].chunk.contextual_text() for f in fused]
                    )
                trace.add_usage(reranked.usage)
                rerank_scores = reranked.scores
                if len(rerank_scores) != len(fused):
                    raise ProviderError(self._reranker.name, "score count mismatch")
            except ProviderError:
                rerank_scores = None
                degraded.append("rerank")

        order = self._order(fused, rerank_scores)[:top_n]
        candidates = tuple(
            ScoredChunk(
                chunk=by_key[f.key].chunk,
                dense_rank=f.ranks.get(DENSE),
                dense_score=dense_score.get(f.key),
                lexical_rank=f.ranks.get(LEXICAL),
                lexical_score=lexical_score.get(f.key),
                rrf_score=f.score,
                rerank_score=score,
                final_rank=i,
            )
            for i, (f, score) in enumerate(order, start=1)
        )
        return RetrievalResult(
            query=query,
            candidates=candidates,
            confidence=self._confidence(candidates, degraded),
            degraded=tuple(degraded),
        )

    async def retrieve_parts(
        self,
        query: RetrievalQuery,
        parts: Sequence[str],
        trace: TraceRecorder | None = None,
        *,
        slots: Sequence[int] | None = None,
    ) -> RetrievalResult:
        """Search and rerank each part of a split question on its own (concurrently), then
        interleave the rankings (see :func:`interleave_parts`). Stage timings add up across
        the parts."""
        trace = trace or TraceRecorder()
        results = await asyncio.gather(
            *(self.retrieve(query.model_copy(update={"text": part}), trace) for part in parts)
        )
        top_n = query.top_n or self._s.rerank_top_n
        return interleave_parts(query, parts, results, top_n, slots=slots)

    @staticmethod
    def _order(
        fused: Sequence[Fused[str]], scores: Sequence[float] | None
    ) -> list[tuple[Fused[str], float | None]]:
        if scores is None:
            return [(f, None) for f in fused]
        # Stable sort: equal rerank scores keep their RRF order.
        paired = list(zip(fused, scores, strict=True))
        return [(f, s) for f, s in sorted(paired, key=lambda p: -p[1])]

    def _confidence(
        self, candidates: Sequence[ScoredChunk], degraded: Sequence[RetrievalComponent]
    ) -> float:
        if not candidates or "rerank" in degraded:
            return 0.0
        top = candidates[0]
        if top.rerank_score is not None:
            return top.rerank_score
        # No reranker configured: RRF normalised by the best achievable score.
        return min(1.0, top.rrf_score / max_rrf_score(self._s.rrf_k, self.weights))
