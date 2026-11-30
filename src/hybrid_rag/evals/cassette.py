"""Record/replay of every model call (embeddings, rerank, generation, judge).

Keys are SHA-256 hashes of the canonical request (model + inputs), so a replay hits only
when the exact same request recurs; any change to prompts, chunking or models shows up as
a miss instead of silently reusing stale outputs. Files are JSONL sorted by key, which
keeps diffs reviewable when a cassette is re-recorded.

Embedding vectors are rounded to 6 decimals *before* being returned in record mode too, so
a recorded run and its replay see bit-identical inputs.
"""

import hashlib
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import Any, Literal

from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.providers.base import EmbeddingProvider, Embeddings, Reranked, Reranker
from hybrid_rag.providers.llm import (
    ChatMessage,
    Completion,
    LLMProvider,
    StreamItem,
    replay_stream,
    stream_completion,
)

CassetteMode = Literal["record", "replay"]


class CassetteMissError(RuntimeError):
    pass


def _usage_dump(u: TokenUsage) -> dict[str, Any]:
    return u.model_dump(exclude={"total_tokens"})


class Cassette:
    def __init__(self, path: Path, mode: CassetteMode) -> None:
        self.path = path
        self.mode = mode
        self.entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry
        elif mode == "replay":
            raise CassetteMissError(f"cassette {path} does not exist; run with mode=record first")

    @staticmethod
    def key(kind: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps({"kind": kind, **payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def lookup(self, kind: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        entry = self.entries.get(self.key(kind, payload))
        if entry is None:
            self.misses += 1
            if self.mode == "replay":
                raise CassetteMissError(f"no recorded {kind} response for this request")
            return None
        self.hits += 1
        response: dict[str, Any] = entry["response"]
        return response

    def put(self, kind: str, payload: dict[str, Any], response: dict[str, Any]) -> None:
        k = self.key(kind, payload)
        self.entries[k] = {"key": k, "kind": kind, "response": response}

    def save(self) -> None:
        if self.mode != "record":
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(self.entries[k], sort_keys=True, ensure_ascii=False)
            for k in sorted(self.entries)
        ]
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def _close(inner: object | None) -> None:
    closer = getattr(inner, "aclose", None)
    if closer is not None:
        await closer()


class CassetteEmbedder:
    def __init__(
        self, inner: EmbeddingProvider | None, cassette: Cassette, *, model: str, dimensions: int
    ) -> None:
        self._inner = inner
        self._c = cassette
        self._model = inner.model if inner else model
        self._dims = inner.dimensions if inner else dimensions

    async def aclose(self) -> None:
        await _close(self._inner)

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dims

    async def _call(self, op: str, texts: list[str]) -> Embeddings:
        payload = {"model": self._model, "op": op, "texts": texts}
        hit = self._c.lookup("embed", payload)
        if hit is None:
            assert self._inner is not None
            fresh = await (
                self._inner.embed_query(texts[0])
                if op == "query"
                else self._inner.embed_documents(texts)
            )
            hit = {
                "vectors": [[round(x, 6) for x in v] for v in fresh.vectors],
                "usage": _usage_dump(fresh.usage),
            }
            self._c.put("embed", payload, hit)
        return Embeddings(vectors=hit["vectors"], usage=TokenUsage(**hit["usage"]))

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        return await self._call("documents", list(texts))

    async def embed_query(self, text: str) -> Embeddings:
        return await self._call("query", [text])


class CassetteReranker:
    def __init__(self, inner: Reranker | None, cassette: Cassette, *, name: str) -> None:
        self._inner = inner
        self._c = cassette
        self._name = inner.name if inner else name

    async def aclose(self) -> None:
        await _close(self._inner)

    @property
    def name(self) -> str:
        return self._name

    async def score(self, query: str, passages: Sequence[str]) -> Reranked:
        payload = {"model": self._name, "query": query, "passages": list(passages)}
        hit = self._c.lookup("rerank", payload)
        if hit is None:
            assert self._inner is not None
            fresh = await self._inner.score(query, passages)
            hit = {"scores": fresh.scores, "usage": _usage_dump(fresh.usage)}
            self._c.put("rerank", payload, hit)
        if "usage" not in hit:
            # Silently replaying zero usage would understate cost; make the gap visible.
            raise CassetteMissError(
                "rerank entry was recorded without usage; re-record it or migrate the cassette"
            )
        return Reranked(scores=[float(s) for s in hit["scores"]], usage=TokenUsage(**hit["usage"]))


class CassetteLLM:
    def __init__(self, inner: LLMProvider | None, cassette: Cassette, *, model: str) -> None:
        self._inner = inner
        self._c = cassette
        self._model = inner.model if inner else model

    async def aclose(self) -> None:
        await _close(self._inner)

    @property
    def model(self) -> str:
        return self._model

    def _payload(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        return {"model": self._model, "messages": [[m.role, m.content] for m in messages]}

    def _store(self, payload: dict[str, Any], fresh: Completion) -> None:
        self._c.put(
            "chat",
            payload,
            {
                "text": fresh.text,
                "usage": _usage_dump(fresh.usage),
                "finish_reason": fresh.finish_reason,
            },
        )

    @staticmethod
    def _completion(hit: dict[str, Any]) -> Completion:
        return Completion(
            text=hit["text"], usage=TokenUsage(**hit["usage"]), finish_reason=hit["finish_reason"]
        )

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        payload = self._payload(messages)
        hit = self._c.lookup("chat", payload)
        if hit is not None:
            return self._completion(hit)
        assert self._inner is not None
        fresh = await self._inner.complete(messages)
        self._store(payload, fresh)
        return fresh

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncGenerator[StreamItem, None]:
        """Same key as :meth:`complete`: a streamed and a plain call share one recording.

        Recording passes the provider's deltas through as they arrive; replay streams the
        recorded text word by word.
        """
        payload = self._payload(messages)
        hit = self._c.lookup("chat", payload)
        if hit is not None:
            async for item in replay_stream(self._completion(hit)):
                yield item
            return
        assert self._inner is not None
        async with aclosing(stream_completion(self._inner, messages)) as items:
            async for item in items:
                if isinstance(item, Completion):
                    self._store(payload, item)
                yield item
