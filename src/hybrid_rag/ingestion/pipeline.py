"""Ingest: normalise -> fingerprint -> (skip if unchanged) -> chunk -> embed -> atomic upsert."""

import asyncio
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from hybrid_rag.domain.models import ChunkingConfig, Document, DocumentIn, IngestOutcome
from hybrid_rag.ingestion.chunking import CHUNKER_VERSION, chunk_document
from hybrid_rag.ingestion.tokenizers import Tokenizer
from hybrid_rag.providers.base import EmbeddingProvider
from hybrid_rag.storage.base import ChunkStore
from hybrid_rag.text import normalize_text, sha256_hex


class IngestError(ValueError):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


class IngestionPipeline:
    def __init__(
        self,
        store: ChunkStore,
        embedder: EmbeddingProvider,
        chunking: ChunkingConfig,
        *,
        tokenizer: Tokenizer | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._chunking = chunking
        self._tokenizer = tokenizer
        self._clock = clock

    def fingerprint(self, doc: DocumentIn, content_sha256: str, config: ChunkingConfig) -> str:
        """Everything that influences stored chunks or vectors. Equal => nothing to do."""
        payload: dict[str, object] = {
            "content": content_sha256,
            "title": doc.title,
            "metadata": doc.metadata,
            "chunker": CHUNKER_VERSION,
            "chunking": config.model_dump(mode="json"),
            "embedding": [self._embedder.model, self._embedder.dimensions],
        }
        # Only a non-default tier enters the hash, so official documents ingested before trust
        # tiers existed keep their fingerprint and are not re-embedded on upgrade.
        if doc.trust != "official":
            payload["trust"] = doc.trust
        return sha256_hex(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    async def ingest(
        self, docs: Sequence[DocumentIn], chunking: ChunkingConfig | None = None
    ) -> list[IngestOutcome]:
        explicit = [d.doc_id for d in docs if d.doc_id is not None]
        dupes = sorted({i for i in explicit if explicit.count(i) > 1})
        if dupes:
            raise IngestError(f"duplicate doc_id in batch: {dupes}")
        cfg = chunking or self._chunking
        return [await self.ingest_one(d, cfg) for d in docs]

    async def ingest_one(self, doc: DocumentIn, config: ChunkingConfig) -> IngestOutcome:
        text = normalize_text(doc.text)
        if not text.strip():
            raise IngestError(f"document {doc.doc_id or doc.title!r} is empty after normalisation")
        sha = sha256_hex(text)
        doc_id = doc.doc_id or sha[:16]
        fp = self.fingerprint(doc, sha, config)

        existing = await self._store.get_document(doc_id)
        if existing is not None and existing.ingest_fingerprint == fp:
            return IngestOutcome(
                doc_id=doc_id,
                content_sha256=sha,
                chunk_count=await self._store.count_chunks(doc_id),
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
        )
        embeddings = await self._embedder.embed_documents([c.contextual_text() for c in chunks])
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
        )
        await self._store.upsert_document(document, chunks, embeddings.vectors)
        return IngestOutcome(
            doc_id=doc_id,
            content_sha256=sha,
            chunk_count=len(chunks),
            status="updated" if existing else "created",
        )
