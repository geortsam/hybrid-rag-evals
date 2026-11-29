"""Deterministic offline providers for tests, CI and demos.

They are not mocks: they produce *meaningful* signals (hashed n-gram embeddings, lexical
overlap relevance), so retrieval tests exercise real ranking behaviour without a network.
"""

import hashlib
import math
from collections.abc import Sequence

from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import Embeddings, ProviderError, Reranked
from hybrid_rag.text import STOPWORDS, content_terms, word_tokens


def _bucket(feature: str, dims: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dims, (1.0 if (value >> 63) & 1 else -1.0)


class HashingEmbedder:
    """Feature-hashed bag of words + character trigrams, L2-normalised.

    Trigrams give it fuzzy matching that BM25 lacks ("refunds" ~ "refund"), so dense and
    lexical retrieval disagree in realistic ways and fusion is actually exercised.
    """

    def __init__(self, dimensions: int = 256, model: str = "fake-hashing") -> None:
        self._dims = dimensions
        self._model = model
        self.calls = 0
        self.fail_next = False  # test hook: simulate an outage

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dims

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        for tok in word_tokens(text):
            if tok in STOPWORDS:
                continue
            feats = [f"w:{tok}"] + [f"g:{tok[i : i + 3]}" for i in range(max(1, len(tok) - 2))]
            for feat in feats:
                idx, sign = _bucket(feat, self._dims)
                vec[idx] += sign * (2.0 if feat.startswith("w:") else 0.5)
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            idx, _ = _bucket("__empty__", self._dims)
            vec[idx] = 1.0
            return vec
        return [x / norm for x in vec]

    async def _embed(self, texts: Sequence[str]) -> Embeddings:
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise ProviderError("fake", "simulated embedding outage")
        tokens = sum(len(word_tokens(t)) for t in texts)
        return Embeddings(
            vectors=[self._vector(t) for t in texts],
            usage=TokenUsage(model=self._model, prompt_tokens=tokens),
        )

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> Embeddings:
        return await self._embed([text])


class OverlapReranker:
    """Relevance = share of the query's content terms present in the passage."""

    def __init__(self) -> None:
        self.fail_next = False

    @property
    def name(self) -> str:
        return "fake-overlap"

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        if self.fail_next:
            self.fail_next = False
            raise ProviderError("fake", "simulated reranker outage")
        q = content_terms(query)
        scores = [len(q & content_terms(p)) / len(q) if q else 0.0 for p in passages]
        return Reranked(scores=scores, usage=TokenUsage(model=self.name))
