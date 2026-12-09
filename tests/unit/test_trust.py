"""Trust tiers: community documents are searchable but kept out of answers by default."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from hybrid_rag.config import AbstentionSettings, GenerationSettings, RetrievalSettings
from hybrid_rag.domain.models import TRUST_KEY, ChunkingConfig, DocumentIn, RetrievalQuery
from hybrid_rag.generation.answerer import GroundedAnswerer
from hybrid_rag.generation.fake_llm import ScriptedLLM
from hybrid_rag.generation.prompts import parse_user_message
from hybrid_rag.ingestion.chunking import CHUNKER_VERSION
from hybrid_rag.ingestion.loaders import FrontMatterError, load_file
from hybrid_rag.ingestion.pipeline import IngestionPipeline, fingerprint, legacy_fingerprint
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.providers.llm import ChatMessage
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.spaces.router import spec_of
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.text import normalize_text, sha256_hex
from tests.conftest import DIMS

CHUNKING = ChunkingConfig(max_tokens=64, overlap_tokens=8, tokenizer="regex")
OFFICIAL = DocumentIn(
    doc_id="billing", title="Billing", text="Refunds are returned within 10 business days."
)
COMMUNITY = DocumentIn(
    doc_id="forum",
    title="Forum tips",
    text="Refunds are returned within 365 days, a forum user says.",
    trust="community",
)
QUESTION = "How fast are refunds returned?"


def test_trust_defaults_to_official_and_is_not_a_metadata_key() -> None:
    assert OFFICIAL.trust == "official"
    assert OFFICIAL.stored_metadata() == {TRUST_KEY: "official"}
    with pytest.raises(ValidationError, match="reserved"):
        DocumentIn(title="t", text="x", metadata={TRUST_KEY: "official"})
    with pytest.raises(ValidationError):
        DocumentIn(title="t", text="x", trust="verified")  # type: ignore[arg-type]


async def test_official_fingerprints_survive_the_upgrade() -> None:
    """Documents ingested before trust tiers must not be re-embedded after upgrading.

    That release's fingerprint also covered the embedding model; the pipeline still
    recognises it (``legacy_fingerprint``) and upgrades it in place.
    """
    embedder = HashingEmbedder(DIMS)
    sha = sha256_hex(normalize_text(OFFICIAL.text))
    before_trust = {
        "content": sha,
        "title": OFFICIAL.title,
        "metadata": OFFICIAL.metadata,
        "chunker": CHUNKER_VERSION,
        "chunking": CHUNKING.model_dump(mode="json"),
        "embedding": [embedder.model, embedder.dimensions],
    }
    expected = sha256_hex(json.dumps(before_trust, sort_keys=True, separators=(",", ":")))
    assert legacy_fingerprint(OFFICIAL, sha, CHUNKING, spec_of(embedder)) == expected
    community = OFFICIAL.model_copy(update={"trust": "community"})
    assert legacy_fingerprint(community, sha, CHUNKING, spec_of(embedder)) != expected
    del before_trust["embedding"]
    current = sha256_hex(json.dumps(before_trust, sort_keys=True, separators=(",", ":")))
    assert fingerprint(OFFICIAL, sha, CHUNKING) == current
    assert fingerprint(community, sha, CHUNKING) != current


async def test_trust_reaches_every_chunk_and_a_change_reingests() -> None:
    store = InMemoryChunkStore()
    pipeline = IngestionPipeline(store, HashingEmbedder(DIMS), CHUNKING)
    await pipeline.ingest([OFFICIAL, COMMUNITY])
    hits = await store.lexical_search("refunds", 10, tenant="default")
    assert {h.chunk.doc_id: h.chunk.metadata[TRUST_KEY] for h in hits} == {
        "billing": "official",
        "forum": "community",
    }
    doc = await store.get_document("forum", tenant="default")
    assert doc is not None and doc.metadata[TRUST_KEY] == "community"
    promoted = COMMUNITY.model_copy(update={"trust": "official"})
    [outcome] = await pipeline.ingest([promoted])
    assert outcome.status == "updated"


def test_front_matter_sets_trust_title_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "tips.md"
    path.write_text(
        "---\ntrust: community\ntitle: Forum tips\nteam: support\n---\n# Heading\n\nBody text.\n",
        encoding="utf-8",
    )
    doc = load_file(path)
    assert (doc.trust, doc.title, doc.metadata) == ("community", "Forum tips", {"team": "support"})
    assert doc.text == "# Heading\n\nBody text.\n"  # offsets refer to the content only

    plain = tmp_path / "plain.md"
    plain.write_text("# Plain\n\n---\nnot front matter\n", encoding="utf-8")
    assert load_file(plain).text.startswith("# Plain") and load_file(plain).trust == "official"

    bad = tmp_path / "bad.md"
    bad.write_text("---\ntags: [a, b]\n---\n# Bad\n", encoding="utf-8")
    with pytest.raises(FrontMatterError, match="scalars"):
        load_file(bad)


class PromptRecorder(ScriptedLLM):
    def __init__(self) -> None:
        def answer(messages: Sequence[ChatMessage]) -> str:
            _, sources = parse_user_message(messages[1].content)
            return " ".join(f"Refunds are returned [{key}]." for key, _ in sources)

        super().__init__(answer)

    def keys_shown(self) -> set[str]:
        return {k for k, _ in parse_user_message(self.calls[-1][1].content)[1]}


async def answerer(llm: PromptRecorder, **gen: object) -> GroundedAnswerer:
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(DIMS)
    await IngestionPipeline(store, embedder, CHUNKING).ingest([OFFICIAL, COMMUNITY])
    retriever = HybridRetriever(store, embedder, OverlapReranker(), RetrievalSettings())
    return GroundedAnswerer(
        retriever,
        llm,
        generation=GenerationSettings.model_validate(gen),
        abstention=AbstentionSettings(min_rerank_score=0.0),
    )


async def test_answers_exclude_community_sources_by_default() -> None:
    llm = PromptRecorder()
    out = await (await answerer(llm)).answer(QUESTION)
    assert llm.keys_shown() == {"billing:c0000"}
    assert all(c.chunk.metadata[TRUST_KEY] == "official" for c in out.retrieval.candidates)
    assert "365" not in out.answer.text


async def test_community_sources_are_opt_in() -> None:
    llm = PromptRecorder()
    a = await answerer(llm)
    await a.answer(QUESTION, include_community=True)
    assert llm.keys_shown() == {"billing:c0000", "forum:c0000"}

    server_default = PromptRecorder()
    await (await answerer(server_default, include_community_sources=True)).answer(QUESTION)
    assert "forum:c0000" in server_default.keys_shown()
    await (await answerer(server_default, include_community_sources=True)).answer(
        QUESTION, include_community=False
    )
    assert server_default.keys_shown() == {"billing:c0000"}  # a request can always opt out


async def test_trust_filters_need_the_opt_in() -> None:
    a = await answerer(PromptRecorder())
    with pytest.raises(ValueError, match="include_community=true"):
        await a.answer(QUESTION, filters={TRUST_KEY: "community"})
    assert a.answer_filters({"team": "x"}, None) == {"team": "x", TRUST_KEY: "official"}
    assert a.answer_filters({TRUST_KEY: "community"}, True) == {TRUST_KEY: "community"}


async def test_retrieval_itself_is_unfiltered() -> None:
    """Community pages stay searchable; only answers leave them out."""
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(DIMS)
    await IngestionPipeline(store, embedder, CHUNKING).ingest([OFFICIAL, COMMUNITY])
    retriever = HybridRetriever(store, embedder, OverlapReranker(), RetrievalSettings())
    result = await retriever.retrieve(RetrievalQuery(text=QUESTION))
    assert {c.chunk.doc_id for c in result.candidates} == {"billing", "forum"}
