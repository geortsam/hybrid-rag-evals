"""Vectors made ahead of time: the file, the embedder that reads it, and the CLI that builds it."""

import ast
import gzip
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hybrid_rag.cli import app
from hybrid_rag.config import EmbeddingSettings, RetrievalSettings
from hybrid_rag.domain.models import ChunkingConfig, DocumentIn, RetrievalQuery
from hybrid_rag.factory import build_embedder
from hybrid_rag.ingestion.loaders import load_paths
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.base import Embeddings
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.providers.vector_file import (
    PrecomputedEmbedder,
    VectorFileError,
    load_vectors,
    save_vectors,
    text_key,
    with_vector_file,
)
from hybrid_rag.retrieval.hybrid import HybridRetriever
from hybrid_rag.storage.memory import InMemoryChunkStore

DIMS = 32
CHUNKING = ChunkingConfig(max_tokens=32, overlap_tokens=4, tokenizer="regex")
DOCS = [
    DocumentIn(
        doc_id="regions",
        title="Regions",
        text="The region is chosen when a workspace is created. It cannot be changed later. "
        "To move data, create a new workspace in the other region and ingest the data again.",
    ),
    DocumentIn(
        doc_id="tokens",
        title="Tokens",
        text="Error ORB-4012 means the token expired. Workspace admins create replacement tokens.",
    ),
]


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(DIMS)
        self.embedded: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        self.embedded.extend(texts)
        return await super().embed_documents(texts)


def made_with(model: str = "fake-hashing") -> dict[str, object]:
    return {"model": model, "dimensions": DIMS, "document_prefix": ""}


# ------------------------------------------------------------------ the file ---


def test_vectors_survive_the_file_exactly(tmp_path: Path) -> None:
    path = tmp_path / "v.json.gz"
    vectors = {text_key("a"): [0.5, -0.25] + [0.0] * (DIMS - 2), text_key("b"): [1.0] * DIMS}
    save_vectors(path, vectors, model="m", dimensions=DIMS)
    assert load_vectors(path, model="m", dimensions=DIMS) == vectors
    first = path.read_bytes()
    save_vectors(path, dict(reversed(vectors.items())), model="m", dimensions=DIMS)
    assert path.read_bytes() == first  # same vectors, same bytes: rebuilds don't churn


def test_a_file_from_another_model_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "v.json.gz"
    save_vectors(path, {text_key("a"): [0.0] * DIMS}, model="m", dimensions=DIMS)
    with pytest.raises(VectorFileError, match="made with m"):
        load_vectors(path, model="other", dimensions=DIMS)
    with pytest.raises(VectorFileError):
        load_vectors(path, model="m", dimensions=DIMS, document_prefix="search_document: ")
    with pytest.raises(VectorFileError):
        load_vectors(path, model="m", dimensions=DIMS * 2)


@pytest.mark.parametrize(
    "content",
    [
        b"not gzip",
        gzip.compress(b"[1, 2]"),
        gzip.compress(json.dumps({"format": 99}).encode()),
        gzip.compress(
            json.dumps(
                {
                    "format": 1,
                    "model": "m",
                    "dimensions": DIMS,
                    "document_prefix": "",
                    "vectors": {"k": "AAAA"},
                }
            ).encode()
        ),
    ],
)
def test_a_damaged_file_is_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "v.json.gz"
    path.write_bytes(content)
    with pytest.raises(VectorFileError):
        load_vectors(path, model="m", dimensions=DIMS)


def test_an_unusable_file_falls_back_to_live_embedding(tmp_path: Path) -> None:
    inner = HashingEmbedder(DIMS)
    assert with_vector_file(inner, tmp_path / "missing.json.gz") is inner
    other = tmp_path / "other.json.gz"
    save_vectors(other, {}, model="another-model", dimensions=DIMS)
    assert with_vector_file(inner, other) is inner
    mine = tmp_path / "mine.json.gz"
    save_vectors(mine, {}, model=inner.model, dimensions=DIMS)
    assert isinstance(with_vector_file(inner, mine), PrecomputedEmbedder)


# ------------------------------------------------------------------ the embedder ---


async def test_known_passages_are_not_embedded_again() -> None:
    live = HashingEmbedder(DIMS)
    known = (await live.embed_documents(["known passage"])).vectors[0]
    inner = CountingEmbedder()
    embedder = PrecomputedEmbedder(inner, {text_key("known passage"): known})

    both = await embedder.embed_documents(["known passage", "new passage"])
    assert inner.embedded == ["new passage"]
    assert both.vectors == (await live.embed_documents(["known passage", "new passage"])).vectors
    assert (embedder.hits, embedder.misses) == (1, 1)

    inner.embedded.clear()
    only_known = await embedder.embed_documents(["known passage"])
    assert inner.embedded == [] and only_known.usage.prompt_tokens == 0
    assert text_key("new passage") not in embedder.vectors  # not recording

    await embedder.embed_query("known passage")
    assert inner.embedded == []  # queries are never answered from the file


async def ingest(embedder: CountingEmbedder | PrecomputedEmbedder) -> InMemoryChunkStore:
    store = InMemoryChunkStore()
    await IngestionPipeline(store, embedder, CHUNKING).ingest(DOCS)
    return store


async def test_a_corpus_ingested_from_the_file_searches_the_same(tmp_path: Path) -> None:
    recorder = PrecomputedEmbedder(CountingEmbedder(), record=True)
    live_store = await ingest(recorder)
    path = tmp_path / "v.json.gz"
    save_vectors(path, recorder.vectors, **made_with())  # type: ignore[arg-type]

    inner = CountingEmbedder()
    embedder = with_vector_file(inner, path)
    assert isinstance(embedder, PrecomputedEmbedder)
    file_store = await ingest(embedder)
    assert inner.embedded == []
    assert embedder.hits == len(recorder.vectors)

    settings = RetrievalSettings(dense_k=5, lexical_k=5, rerank_candidates=5, rerank_top_n=3)
    query = RetrievalQuery(text="Who creates replacement tokens?")
    results = [
        await HybridRetriever(store, HashingEmbedder(DIMS), None, settings).retrieve(query)
        for store in (live_store, file_store)
    ]
    ranked = [
        [(c.chunk.key, round(c.dense_score or 0.0, 6)) for c in r.candidates] for r in results
    ]
    assert ranked[0] == ranked[1] and ranked[0]


def test_the_setting_wraps_the_configured_embedder(tmp_path: Path) -> None:
    path = tmp_path / "v.json.gz"
    save_vectors(path, {}, model="fake-hashing", dimensions=DIMS)
    plain = EmbeddingSettings(kind="fake", model="fake-hashing", dimensions=DIMS)
    assert isinstance(build_embedder(plain), HashingEmbedder)
    wrapped = plain.model_copy(update={"vector_file": path})
    assert isinstance(build_embedder(wrapped), PrecomputedEmbedder)


# ------------------------------------------------------------------ the CLI ---


def test_build_reuses_what_it_can_and_drops_what_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in {
        "HRAG_EMBEDDING__KIND": "fake",
        "HRAG_EMBEDDING__MODEL": "fake-hashing",
        "HRAG_EMBEDDING__DIMENSIONS": str(DIMS),
        "HRAG_CHUNKING__TOKENIZER": "regex",
        "HRAG_CHUNKING__MAX_TOKENS": "32",
        "HRAG_CHUNKING__OVERLAP_TOKENS": "4",
    }.items():
        monkeypatch.setenv(name, value)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for doc in DOCS:
        (corpus / f"{doc.doc_id}.md").write_text(f"# {doc.title}\n\n{doc.text}\n", "utf-8")
    out = tmp_path / "vectors" / "corpus.json.gz"

    def build() -> dict[str, object]:
        result = CliRunner().invoke(app, ["vectors", "build", str(corpus), "--out", str(out)])
        assert result.exit_code == 0, result.output
        summary: dict[str, object] = json.loads(result.output.strip().splitlines()[-1])
        return summary

    first = build()
    assert first["embedded"] == first["passages"] and first["reused"] == 0
    assert out.is_file()

    again = build()
    assert again["embedded"] == 0 and again["reused"] == first["passages"]

    (corpus / "tokens.md").unlink()
    smaller = build()
    assert smaller["embedded"] == 0 and smaller["dropped"]
    assert len(load_vectors(out, **made_with())) == smaller["passages"]  # type: ignore[arg-type]


# ------------------------------------------------------------------ the demo's file ---

ROOT = Path(__file__).resolve().parents[2]


def demo_settings() -> dict[str, str]:
    """The plain string settings in vercel_app.DEMO, read without importing it (importing
    configures the process for the demo)."""
    tree = ast.parse((ROOT / "vercel_app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "DEMO" for t in node.targets
        ):
            assert isinstance(node.value, ast.Dict)
            return {
                str(k.value): str(v.value)
                for k, v in zip(node.value.keys, node.value.values, strict=True)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
    raise AssertionError("no DEMO settings in vercel_app.py")


@pytest.mark.network
async def test_the_demo_ships_a_vector_for_every_passage() -> None:
    """A stale file still works (missing passages are embedded live) but brings the slow cold
    start back. Rebuild it with `python vercel_app.py`."""
    demo = demo_settings()
    tokenizer = demo["HRAG_CHUNKING__TOKENIZER"]
    try:
        tiktoken = pytest.importorskip("tiktoken")
        tiktoken.get_encoding(tokenizer)
    except Exception as exc:  # the encoding is downloaded on first use
        pytest.skip(f"tokenizer {tokenizer} unavailable offline: {exc}")
    chunking = ChunkingConfig(
        tokenizer=tokenizer,
        max_tokens=int(demo["HRAG_CHUNKING__MAX_TOKENS"]),
        overlap_tokens=int(demo["HRAG_CHUNKING__OVERLAP_TOKENS"]),
    )
    dims = int(demo["HRAG_EMBEDDING__DIMENSIONS"])
    # Stands in for the real model: any passage not in the file would be "embedded" by it.
    stand_in = HashingEmbedder(dims, model=demo["HRAG_EMBEDDING__MODEL"])
    vectors = next((ROOT / "evals" / "vectors").glob("orbitra_v2.*.json.gz"))
    embedder = with_vector_file(stand_in, vectors)
    assert isinstance(embedder, PrecomputedEmbedder), "the file is unreadable or for another model"
    corpus = load_paths([ROOT / "evals" / "corpus" / "orbitra_v2"])
    await IngestionPipeline(InMemoryChunkStore(), embedder, chunking).ingest(corpus)
    assert embedder.misses == 0, "evals/vectors is stale: run `python vercel_app.py`"
    assert embedder.hits == len(embedder.vectors)  # and holds nothing unused
