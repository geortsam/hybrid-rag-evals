"""Ingest: normalise -> fingerprint -> (skip if unchanged) -> chunk -> embed -> atomic upsert.

Chunks are embedded once per live embedding space (normally one; two during a model
switch) and written with all their vectors in one transaction.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

from hybrid_rag.domain.models import (
    DEFAULT_TENANT,
    Chunk,
    ChunkingConfig,
    Document,
    DocumentIn,
    IngestOutcome,
    SpaceSpec,
)
from hybrid_rag.ingestion.chunking import CHUNKER_VERSION, chunk_document
from hybrid_rag.ingestion.tokenizers import Tokenizer
from hybrid_rag.providers.base import EmbeddingProvider
from hybrid_rag.spaces.router import SpaceRouter
from hybrid_rag.storage.base import ChunkStore, SpacesChangedError
from hybrid_rag.text import normalize_text, sha256_hex

_WRITE_ATTEMPTS = 3  # a space appearing between reading the spaces and writing is rare

Progress = Callable[[int, IngestOutcome], Awaitable[None]]
"""Called after each document with how many are done and that document's outcome."""


class IngestError(ValueError):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _payload(doc: DocumentIn, content_sha256: str, config: ChunkingConfig) -> dict[str, object]:
    payload: dict[str, object] = {
        "content": content_sha256,
        "title": doc.title,
        "metadata": doc.metadata,
        "chunker": CHUNKER_VERSION,
        "chunking": config.model_dump(mode="json"),
    }
    # Only a non-default tier enters the hash, so official documents ingested before trust
    # tiers existed keep their fingerprint and are not re-embedded on upgrade.
    if doc.trust != "official":
        payload["trust"] = doc.trust
    return payload


def _hash(payload: dict[str, object]) -> str:
    return sha256_hex(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def fingerprint(doc: DocumentIn, content_sha256: str, config: ChunkingConfig) -> str:
    """Everything that determines the stored chunks. Equal => nothing to do.

    The embedding model is not part of it: every live space gets a vector for every chunk
    (written together, or backfilled), so a model switch never needs re-ingestion.
    """
    return _hash(_payload(doc, content_sha256, config))


def legacy_fingerprint(
    doc: DocumentIn, content_sha256: str, config: ChunkingConfig, spec: SpaceSpec
) -> str:
    """The fingerprint before embedding spaces, which included the one model and size."""
    payload = _payload(doc, content_sha256, config)
    payload["embedding"] = [spec.model, spec.dimensions]
    return _hash(payload)


class IngestionPipeline:
    def __init__(
        self,
        store: ChunkStore,
        embedder: EmbeddingProvider | SpaceRouter,
        chunking: ChunkingConfig,
        *,
        tokenizer: Tokenizer | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        """``embedder``: a router over the configured models, or one embedder."""
        self._store = store
        self._spaces = (
            embedder if isinstance(embedder, SpaceRouter) else SpaceRouter.single(store, embedder)
        )
        self._chunking = chunking
        self._tokenizer = tokenizer
        self._clock = clock

    def fingerprint(self, doc: DocumentIn, content_sha256: str, config: ChunkingConfig) -> str:
        return fingerprint(doc, content_sha256, config)

    async def ingest(
        self,
        docs: Sequence[DocumentIn],
        chunking: ChunkingConfig | None = None,
        *,
        tenant: str = DEFAULT_TENANT,
        on_progress: Progress | None = None,
    ) -> list[IngestOutcome]:
        """Ingest into ``tenant``, one document at a time, reporting each to ``on_progress``."""
        explicit = [d.doc_id for d in docs if d.doc_id is not None]
        dupes = sorted({i for i in explicit if explicit.count(i) > 1})
        if dupes:
            raise IngestError(f"duplicate doc_id in batch: {dupes}")
        cfg = chunking or self._chunking
        outcomes: list[IngestOutcome] = []
        for d in docs:
            outcomes.append(await self.ingest_one(d, cfg, tenant=tenant))
            if on_progress is not None:
                await on_progress(len(outcomes), outcomes[-1])
        return outcomes

    async def _unchanged(
        self, doc: DocumentIn, sha: str, config: ChunkingConfig, existing: Document, fp: str
    ) -> bool:
        if existing.ingest_fingerprint == fp:
            return True
        # Written before embedding spaces: same content under the old fingerprint scheme.
        # Upgrade the stored fingerprint in place instead of re-embedding everything.
        for space in await self._spaces.spaces():
            if existing.ingest_fingerprint == legacy_fingerprint(doc, sha, config, space):
                await self._store.set_fingerprint(
                    existing.doc_id, existing.ingest_fingerprint, fp, tenant=existing.tenant
                )
                return True
        return False

    async def ingest_one(
        self, doc: DocumentIn, config: ChunkingConfig, *, tenant: str = DEFAULT_TENANT
    ) -> IngestOutcome:
        text = normalize_text(doc.text)
        if not text.strip():
            raise IngestError(f"document {doc.doc_id or doc.title!r} is empty after normalisation")
        sha = sha256_hex(text)
        doc_id = doc.doc_id or sha[:16]
        fp = self.fingerprint(doc, sha, config)

        existing = await self._store.get_document(doc_id, tenant=tenant)
        if existing is not None and await self._unchanged(doc, sha, config, existing, fp):
            return IngestOutcome(
                doc_id=doc_id,
                content_sha256=sha,
                chunk_count=await self._store.count_chunks(doc_id, tenant=tenant),
                status="unchanged",
            )

        # Chunking is CPU-bound (tokenisation); keep the event loop responsive for the API.
        chunks = await asyncio.to_thread(
            chunk_document,
            doc_id=doc_id,
            title=doc.title,
            text=text,
            config=config,
            metadata=doc.stored_metadata(),
            tokenizer=self._tokenizer,
            tenant=tenant,
        )
        now = self._clock()
        document = Document(
            doc_id=doc_id,
            title=doc.title,
            source_uri=doc.source_uri,
            mime_type=doc.mime_type,
            content_sha256=sha,
            ingest_fingerprint=fp,
            metadata=doc.stored_metadata(),
            created_at=existing.created_at if existing else now,
            updated_at=now,
            tenant=tenant,
        )
        await self._write(document, chunks)
        return IngestOutcome(
            doc_id=doc_id,
            content_sha256=sha,
            chunk_count=len(chunks),
            status="updated" if existing else "created",
        )

    async def _write(self, document: Document, chunks: list[Chunk]) -> None:
        """Embed for every live space and write; re-embed if the spaces changed meanwhile."""
        texts = [c.contextual_text() for c in chunks]
        vectors: dict[int, list[list[float]]] = {}
        for attempt in range(1, _WRITE_ATTEMPTS + 1):
            writers = await self._spaces.writers(fresh=attempt > 1)
            todo = {sid: e for sid, e in writers.items() if sid not in vectors}
            embedded = await asyncio.gather(*(e.embed_documents(texts) for e in todo.values()))
            vectors.update({sid: emb.vectors for sid, emb in zip(todo, embedded, strict=True)})
            vectors = {sid: v for sid, v in vectors.items() if sid in writers}
            try:
                await self._store.upsert_document(document, chunks, vectors)
                return
            except SpacesChangedError:
                if attempt == _WRITE_ATTEMPTS:
                    raise
