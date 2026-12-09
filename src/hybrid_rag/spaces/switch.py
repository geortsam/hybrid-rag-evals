"""Switching embedding models without downtime: create → backfill → activate → (rollback) → drop.

1. ``create`` registers the new model as a *building* space. From then on every ingest
   writes vectors for it too (the store refuses writes that miss a live space).
2. ``backfill`` embeds the chunks written before that, in batches. It is resumable and
   idempotent: it only fills chunks that still lack a vector and never overwrites one.
   It ends by building the space's ANN index without blocking writes.
3. ``activate`` checks that every chunk has a vector and the index is valid, runs a smoke
   test (sampled chunks must find themselves by their own text), and switches in one
   transaction. The old space becomes *standby* and keeps receiving writes.
4. Rolling back is activating the standby space. ``drop`` deletes a space once it is no
   longer needed.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from hybrid_rag.domain.models import EmbeddingSpace, SpaceSpec, SpaceStatus, TokenUsage
from hybrid_rag.providers.base import EmbeddingProvider
from hybrid_rag.spaces.router import NoEmbedderError, SpaceRouter
from hybrid_rag.storage.base import ChunkStore, SpaceError


@dataclass(slots=True)
class BackfillReport:
    space_id: int
    embedded: int = 0  # chunks sent to the embedding model
    added: int = 0  # vectors written (fewer if chunks changed or vanished meanwhile)
    batches: int = 0
    usage: list[TokenUsage] = field(default_factory=list)
    seconds: float = 0.0
    index_ready: bool = False

    @property
    def tokens(self) -> int:
        return sum(u.prompt_tokens for u in self.usage)


@dataclass(frozen=True, slots=True)
class SmokeResult:
    space_id: int
    sampled: int
    found: int
    k: int

    @property
    def rate(self) -> float:
        return self.found / self.sampled if self.sampled else 1.0


async def space(store: ChunkStore, space_id: int) -> EmbeddingSpace:
    found = next((s for s in await store.list_spaces() if s.space_id == space_id), None)
    if found is None:
        raise SpaceError(f"no embedding space {space_id}")
    return found


async def create(store: ChunkStore, spec: SpaceSpec) -> EmbeddingSpace:
    return await store.create_space(spec)


async def backfill(
    store: ChunkStore,
    target: EmbeddingSpace,
    embedder: EmbeddingProvider,
    *,
    batch_size: int = 64,
    on_batch: Callable[[BackfillReport], None] | None = None,
) -> BackfillReport:
    """Fill every chunk that lacks a vector in ``target``, then build its index."""
    report = BackfillReport(space_id=target.space_id)
    start = time.perf_counter()
    stalled_on: str | None = None
    while chunks := await store.chunks_missing_vectors(target.space_id, batch_size):
        if chunks[0].storage_key == stalled_on:
            # Defensive: a batch wrote nothing and the same work came back. Never spin.
            raise SpaceError(f"backfill of space {target.space_id} is not making progress")
        emb = await embedder.embed_documents([c.contextual_text() for c in chunks])
        added = await store.put_vectors(
            target.space_id,
            {c.storage_key: v for c, v in zip(chunks, emb.vectors, strict=True)},
        )
        stalled_on = chunks[0].storage_key if added == 0 else None
        report.added += added
        report.embedded += len(chunks)
        report.batches += 1
        report.usage.append(emb.usage)
        if on_batch is not None:
            on_batch(report)
    await store.build_index(target.space_id)
    report.index_ready = (await store.space_status(target.space_id)).index_ready
    report.seconds = time.perf_counter() - start
    return report


async def smoke_test(
    store: ChunkStore, target: EmbeddingSpace, embedder: EmbeddingProvider, *, sample: int, k: int
) -> SmokeResult:
    """Search each sampled chunk by its own text; count how often it comes back in the top k.

    A working setup scores near 1.0. Wrong task prefixes, a different model behind the URL,
    or broken vectors score far lower, which is what this is meant to catch before users do.
    """
    chunks = await store.sample_chunks(sample)
    found = 0
    for chunk in chunks:
        emb = await embedder.embed_query(chunk.text)
        hits = await store.dense_search(
            emb.vectors[0], k, space_id=target.space_id, tenant=chunk.tenant
        )
        found += any(h.chunk.key == chunk.key for h in hits)
    return SmokeResult(space_id=target.space_id, sampled=len(chunks), found=found, k=k)


@dataclass(frozen=True, slots=True)
class ActivationReport:
    space: EmbeddingSpace
    status: SpaceStatus
    smoke: SmokeResult
    baseline: SmokeResult | None  # the previously active space, for comparison


async def activate(
    router: SpaceRouter,
    store: ChunkStore,
    space_id: int,
    *,
    sample: int,
    k: int,
    min_rate: float,
    force: bool = False,
) -> ActivationReport:
    """Make ``space_id`` the active space, if it is complete and passes the smoke test."""
    target = await space(store, space_id)
    embedder = router.embedder_for(target)
    if embedder is None:
        raise NoEmbedderError(
            f"space {space_id} uses {target.describe()}; configure HRAG_EMBEDDING_NEXT__* for "
            "it so the smoke test can query it"
        )
    status = await store.space_status(space_id)
    if status.missing:
        raise SpaceError(
            f"space {space_id} lacks vectors for {status.missing} of {status.chunks} chunks; "
            "run `hybrid-rag embeddings backfill` first"
        )
    if not status.index_ready:
        raise SpaceError(
            f"space {space_id} has no valid index yet; `hybrid-rag embeddings backfill` builds it"
        )
    smoke = await smoke_test(store, target, embedder, sample=sample, k=k)
    baseline: SmokeResult | None = None
    current = next((s for s in await store.list_spaces() if s.state == "active"), None)
    if current is not None and current.space_id != space_id:
        current_embedder = router.embedder_for(current)
        if current_embedder is not None:
            baseline = await smoke_test(store, current, current_embedder, sample=sample, k=k)
    if smoke.rate < min_rate and not force:
        raise SpaceError(
            f"smoke test: only {smoke.found} of {smoke.sampled} sampled chunks found themselves "
            f"in the top {k} of space {space_id} ({smoke.rate:.0%} < {min_rate:.0%}). Check the "
            "model and its prefixes, or pass --force"
        )
    activated = await store.activate_space(space_id)
    return ActivationReport(
        space=activated,
        status=await store.space_status(space_id),
        smoke=smoke,
        baseline=baseline,
    )


async def drop(store: ChunkStore, space_id: int) -> EmbeddingSpace:
    target = await space(store, space_id)
    await store.drop_space(space_id)
    return target
