"""Okapi BM25 inverted index for the in-memory backend.

Parameters and IDF follow Lucene/Tantivy (which ParadeDB uses), so offline rankings are a
faithful stand-in for production:

    idf(t)   = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    score(d) = sum_t idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

Query terms are de-duplicated; tokens are lowercased unicode words.
"""

import math
from collections import Counter
from collections.abc import Callable

from hybrid_rag.text import word_tokens


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_len: dict[str, int] = {}
        self._doc_terms: dict[str, list[str]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._doc_len)

    def add(self, key: str, text: str) -> None:
        if key in self._doc_len:
            self.remove(key)
        tf = Counter(word_tokens(text))
        length = sum(tf.values())
        self._doc_len[key] = length
        self._doc_terms[key] = list(tf)
        self._total_len += length
        for term, count in tf.items():
            self._postings.setdefault(term, {})[key] = count

    def remove(self, key: str) -> None:
        if key not in self._doc_len:
            return
        self._total_len -= self._doc_len.pop(key)
        for term in self._doc_terms.pop(key):
            plist = self._postings[term]
            del plist[key]
            if not plist:
                del self._postings[term]

    def idf(self, term: str) -> float:
        n = len(self._doc_len)
        df = len(self._postings.get(term, {}))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self, query: str, k: int, allow: Callable[[str], bool] | None = None
    ) -> list[tuple[str, float]]:
        if not self._doc_len or k <= 0:
            return []
        avgdl = self._total_len / len(self._doc_len) or 1.0
        scores: dict[str, float] = {}
        for term in dict.fromkeys(word_tokens(query)):
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for key, tf in plist.items():
                if allow is not None and not allow(key):
                    continue
                norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[key] / avgdl)
                scores[key] = scores.get(key, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
