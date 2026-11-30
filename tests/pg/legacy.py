"""Databases as earlier releases left them, for upgrade tests.

Earlier releases kept one vector per chunk in ``chunks.embedding`` and fingerprinted
documents together with the embedding model. These helpers write exactly that, with SQL,
so upgrade tests do not depend on old code.
"""

import shutil
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.types.json import Jsonb

from hybrid_rag.domain.models import ChunkingConfig, DocumentIn
from hybrid_rag.ingestion.chunking import chunk_document
from hybrid_rag.ingestion.pipeline import legacy_fingerprint
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.spaces.router import spec_of
from hybrid_rag.text import normalize_text, sha256_hex
from tests.pg.conftest import MIGRATIONS


def migrations_up_to(tmp_path: Path, last: str) -> Path:
    """A copy of the migrations directory that stops at ``last`` (e.g. "0004")."""
    target = tmp_path / f"migrations-{last}"
    target.mkdir()
    for f in sorted(MIGRATIONS.glob("[0-9][0-9][0-9][0-9]_*.sql")):
        if f.name[:4] <= last:
            shutil.copy(f, target / f.name)
    return target


async def reset_schema(url: str) -> None:
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA public CASCADE")
        await conn.execute("CREATE SCHEMA public")


async def write_legacy_documents(
    url: str,
    docs: list[DocumentIn],
    embedder: HashingEmbedder,
    chunking: ChunkingConfig,
    *,
    with_trust: bool = True,
) -> None:
    """What the single-space store wrote: vectors in chunks.embedding, the old fingerprint.

    ``with_trust=False`` writes metadata as releases before trust tiers did.
    """
    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with await psycopg.AsyncConnection.connect(url) as conn:
        await register_vector_async(conn)
        async with conn.transaction():
            for doc in docs:
                text = normalize_text(doc.text)
                sha = sha256_hex(text)
                doc_id = doc.doc_id or sha[:16]
                metadata = doc.stored_metadata() if with_trust else dict(doc.metadata)
                chunks = chunk_document(
                    doc_id=doc_id, title=doc.title, text=text, config=chunking, metadata=metadata
                )
                vectors = (
                    await embedder.embed_documents([c.contextual_text() for c in chunks])
                ).vectors
                await conn.execute(
                    "INSERT INTO documents (doc_id, title, source_uri, mime_type, content_sha256, "
                    "ingest_fingerprint, metadata, created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        doc_id, doc.title, doc.source_uri, doc.mime_type, sha,
                        legacy_fingerprint(doc, sha, chunking, spec_of(embedder)),
                        Jsonb(metadata), now, now,
                    ),
                )  # fmt: skip
                for c, v in zip(chunks, vectors, strict=True):
                    await conn.execute(
                        "INSERT INTO chunks (chunk_key, doc_id, chunk_id, ordinal, doc_title, "
                        "text, char_start, char_end, token_count, section_path, metadata, "
                        "embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (
                            c.key, c.doc_id, c.chunk_id, c.ordinal, c.doc_title, c.text,
                            c.char_start, c.char_end, c.token_count, list(c.section_path),
                            Jsonb(c.metadata), v,
                        ),
                    )  # fmt: skip
