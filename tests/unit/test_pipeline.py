from datetime import timedelta

import pytest

from hybrid_rag.domain.models import ChunkingConfig, DocumentIn
from hybrid_rag.ingestion.pipeline import (
    IngestError,
    IngestionPipeline,
    fingerprint,
    legacy_fingerprint,
)
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.spaces.router import NoEmbedderError, spec_of
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.text import sha256_hex
from tests.conftest import CORPUS, FrozenClock


@pytest.fixture
def pipeline(
    memory_store: InMemoryChunkStore,
    embedder: HashingEmbedder,
    chunking: ChunkingConfig,
    clock: FrozenClock,
) -> IngestionPipeline:
    return IngestionPipeline(memory_store, embedder, chunking, clock=clock)


async def test_ingest_then_reingest_is_a_noop(
    pipeline: IngestionPipeline, memory_store: InMemoryChunkStore, embedder: HashingEmbedder
) -> None:
    first = await pipeline.ingest(CORPUS)
    assert {o.status for o in first} == {"created"}
    assert sum(o.chunk_count for o in first) == await memory_store.count_chunks()
    calls = embedder.calls
    second = await pipeline.ingest(CORPUS)
    assert {o.status for o in second} == {"unchanged"}
    assert [o.chunk_count for o in second] == [o.chunk_count for o in first]
    assert embedder.calls == calls, "unchanged documents must not be re-embedded"


async def test_content_change_updates_and_preserves_created_at(
    pipeline: IngestionPipeline, memory_store: InMemoryChunkStore, clock: FrozenClock
) -> None:
    await pipeline.ingest([CORPUS[0]])
    created = clock.now
    clock.now += timedelta(hours=1)
    changed = CORPUS[0].model_copy(update={"text": CORPUS[0].text + "\nNew sentence here."})
    [outcome] = await pipeline.ingest([changed])
    assert outcome.status == "updated"
    stored = await memory_store.get_document("billing", tenant="default")
    assert stored is not None
    assert stored.created_at == created
    assert stored.updated_at == clock.now


async def test_whitespace_only_changes_are_unchanged(pipeline: IngestionPipeline) -> None:
    await pipeline.ingest([CORPUS[0]])
    noisy = CORPUS[0].model_copy(update={"text": CORPUS[0].text.replace("\n", "   \r\n")})
    [outcome] = await pipeline.ingest([noisy])
    assert outcome.status == "unchanged"


@pytest.mark.parametrize(
    "change",
    [
        {"chunking": ChunkingConfig(max_tokens=32, overlap_tokens=0, tokenizer="regex")},
        {"title": "Billing v2"},
        {"metadata": {"team": "other"}},
    ],
)
async def test_config_title_or_metadata_change_triggers_reindex(
    pipeline: IngestionPipeline, change: dict[str, object]
) -> None:
    await pipeline.ingest([CORPUS[0]])
    chunking = change.pop("chunking", None)
    doc = CORPUS[0].model_copy(update=change)
    [outcome] = await pipeline.ingest([doc], chunking=chunking)  # type: ignore[arg-type]
    assert outcome.status == "updated"


async def test_an_embedding_model_change_is_a_switch_not_a_reingest(
    memory_store: InMemoryChunkStore, chunking: ChunkingConfig
) -> None:
    await IngestionPipeline(memory_store, HashingEmbedder(256, "a"), chunking).ingest([CORPUS[0]])
    other_model = IngestionPipeline(memory_store, HashingEmbedder(256, "b"), chunking)
    # Unchanged content stays unchanged: vectors per model are the spaces' business.
    assert (await other_model.ingest([CORPUS[0]]))[0].status == "unchanged"
    # Writing needs an embedder for every live space; this process has none for "a".
    changed = CORPUS[0].model_copy(update={"text": CORPUS[0].text + " More."})
    with pytest.raises(NoEmbedderError, match="cannot write vectors for space 1"):
        await other_model.ingest([changed])


async def test_fingerprints_from_before_embedding_spaces_are_upgraded_in_place(
    memory_store: InMemoryChunkStore, chunking: ChunkingConfig
) -> None:
    embedder = HashingEmbedder(256)
    pipeline = IngestionPipeline(memory_store, embedder, chunking)
    await pipeline.ingest([CORPUS[0]])
    stored = await memory_store.get_document(CORPUS[0].doc_id or "", tenant="default")
    assert stored is not None
    sha = stored.content_sha256
    legacy = legacy_fingerprint(CORPUS[0], sha, chunking, spec_of(embedder))
    assert await memory_store.set_fingerprint(
        stored.doc_id, stored.ingest_fingerprint, legacy, tenant="default"
    )
    calls = embedder.calls
    [outcome] = await pipeline.ingest([CORPUS[0]])
    assert outcome.status == "unchanged" and embedder.calls == calls  # nothing re-embedded
    upgraded = await memory_store.get_document(stored.doc_id, tenant="default")
    assert upgraded is not None
    assert upgraded.ingest_fingerprint == fingerprint(CORPUS[0], sha, chunking)


async def test_doc_id_is_content_addressed_when_omitted(pipeline: IngestionPipeline) -> None:
    doc = DocumentIn(title="t", text="Some body text.")
    [a] = await pipeline.ingest([doc])
    assert a.doc_id == sha256_hex("Some body text.")[:16]
    [b] = await pipeline.ingest([doc.model_copy(update={"text": "Some body text.\n\n"})])
    assert b.doc_id == a.doc_id and b.status == "unchanged"


async def test_batch_validation(pipeline: IngestionPipeline) -> None:
    with pytest.raises(IngestError, match="duplicate"):
        await pipeline.ingest([CORPUS[0], CORPUS[0]])
    with pytest.raises(IngestError, match="empty"):
        await pipeline.ingest([DocumentIn(title="t", text="\n \n\x00")])


async def test_stored_chunks_carry_title_and_metadata(
    pipeline: IngestionPipeline, memory_store: InMemoryChunkStore
) -> None:
    await pipeline.ingest(CORPUS)
    hits = await memory_store.lexical_search("refund", 5, tenant="default")
    assert hits[0].chunk.doc_title == "Billing"
    assert hits[0].chunk.metadata == {"team": "finance", "trust": "official"}
    assert hits[0].chunk.section_path == ("Billing", "Refunds")
