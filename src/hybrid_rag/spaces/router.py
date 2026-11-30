"""Which embedding space serves queries, and which embedder writes each live space.

A process is configured with one or two embedding models (``HRAG_EMBEDDING__*`` and, during
a switch, ``HRAG_EMBEDDING_NEXT__*``). The database decides which space is active; each
process picks the matching embedder. The view of the spaces is cached for
``HRAG_SPACES__REFRESH_S``, which bounds how long a switch takes to reach every replica.
Correctness never depends on the cache: a write for a stale set of spaces is rejected by
the store (:class:`~hybrid_rag.storage.base.SpacesChangedError`) and retried with a fresh view.
"""

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hybrid_rag.config import Settings
from hybrid_rag.domain.models import EmbeddingSpace, SpaceSpec
from hybrid_rag.providers.base import EmbeddingProvider, ProviderError
from hybrid_rag.storage.base import ChunkStore, SpaceError, StoreError


class NoEmbedderError(ProviderError):
    """This process has no embedder for a space it must embed for.

    A :class:`ProviderError`, so queries fall back to BM25 (marked degraded), ingest jobs
    are retried (another worker may be configured for it), and ``/readyz`` reports it.
    """

    def __init__(self, message: str) -> None:
        super().__init__("embedding", message)


@dataclass(frozen=True, slots=True)
class SpaceEmbedder:
    spec: SpaceSpec
    embedder: EmbeddingProvider


def spec_of(
    embedder: EmbeddingProvider, document_prefix: str = "", query_prefix: str = ""
) -> SpaceSpec:
    return SpaceSpec(
        model=embedder.model,
        dimensions=embedder.dimensions,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )


def space_embedders(
    settings: Settings, embedder: EmbeddingProvider, next_embedder: EmbeddingProvider | None
) -> list[SpaceEmbedder]:
    """The configured models, each with the task prefixes its settings give it."""
    current = settings.embedding
    out = [
        SpaceEmbedder(spec_of(embedder, current.document_prefix, current.query_prefix), embedder)
    ]
    if next_embedder is not None:
        nxt = settings.embedding_next or current
        spec = spec_of(next_embedder, nxt.document_prefix, nxt.query_prefix)
        if spec != out[0].spec:
            out.append(SpaceEmbedder(spec, next_embedder))
    return out


class SpaceRouter:
    def __init__(
        self,
        store: ChunkStore,
        embedders: Sequence[SpaceEmbedder],
        *,
        refresh_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not embedders:
            raise ValueError("a SpaceRouter needs at least one embedder")
        self._store = store
        self._entries = list(embedders)
        self._refresh_s = refresh_s
        self._clock = clock
        self._cache: list[EmbeddingSpace] | None = None
        self._fetched_at = 0.0
        self._lock = asyncio.Lock()

    @classmethod
    def single(cls, store: ChunkStore, embedder: EmbeddingProvider) -> "SpaceRouter":
        """One model, no prefixes: what tests and simple setups need."""
        return cls(store, [SpaceEmbedder(spec_of(embedder), embedder)], refresh_s=0.0)

    @property
    def embedders(self) -> list[SpaceEmbedder]:
        return list(self._entries)

    def embedder_for(self, space: SpaceSpec) -> EmbeddingProvider | None:
        spec = space.spec if isinstance(space, EmbeddingSpace) else space
        return next((e.embedder for e in self._entries if e.spec == spec), None)

    async def spaces(self, *, fresh: bool = False) -> list[EmbeddingSpace]:
        """Live spaces, oldest first. An empty store gets its first space here, from the
        first configured model (Postgres gets it from ``db migrate`` instead)."""
        cached = self._cache
        if not fresh and cached is not None and self._clock() - self._fetched_at < self._refresh_s:
            return cached
        async with self._lock:
            spaces = await self._store.list_spaces()
            if not spaces:
                spaces = await self._bootstrap()
            self._cache, self._fetched_at = spaces, self._clock()
            return spaces

    async def _bootstrap(self) -> list[EmbeddingSpace]:
        try:
            return [await self._store.create_space(self._entries[0].spec, active=True)]
        except SpaceError:
            spaces = await self._store.list_spaces()  # another router got there first
            if not spaces:
                raise
            return spaces

    async def active(self) -> tuple[EmbeddingSpace, EmbeddingProvider]:
        """The space that serves queries and the embedder for its queries."""
        spaces = await self.spaces()
        active = next((s for s in spaces if s.state == "active"), None)
        if active is None:  # pragma: no cover - a unique index guarantees exactly one
            raise StoreError("no active embedding space")
        embedder = self.embedder_for(active)
        if embedder is None:
            raise NoEmbedderError(
                f"the active space {active.space_id} uses {active.describe()}, which this "
                f"process has no embedder for ({self._configured()}); set HRAG_EMBEDDING__* "
                "or HRAG_EMBEDDING_NEXT__* to it"
            )
        return active, embedder

    async def writers(self, *, fresh: bool = False) -> dict[int, EmbeddingProvider]:
        """An embedder for every live space: an ingest writes vectors for all of them."""
        spaces = await self.spaces(fresh=fresh)
        out: dict[int, EmbeddingProvider] = {}
        missing: list[EmbeddingSpace] = []
        for space in spaces:
            embedder = self.embedder_for(space)
            if embedder is None:
                missing.append(space)
            else:
                out[space.space_id] = embedder
        if missing:
            names = ", ".join(f"{s.space_id} ({s.describe()}, {s.state})" for s in missing)
            raise NoEmbedderError(
                f"cannot write vectors for space {names}: this process has "
                f"{self._configured()}; configure HRAG_EMBEDDING_NEXT__* for it"
            )
        return out

    def _configured(self) -> str:
        return ", ".join(e.spec.describe() for e in self._entries)
