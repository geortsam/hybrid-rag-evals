"""Document vectors computed ahead of time, so a fresh process need not embed them again.

An in-memory deployment (the Vercel demo) starts empty in every instance and ingests its
corpus at startup; embedding it is most of a cold start. ``hybrid-rag vectors build``
ingests the corpus once and saves every passage's vector to a file;
``HRAG_EMBEDDING__VECTOR_FILE`` points a process at it, and its embedder answers from the
file for any passage it holds. Everything else is unchanged: chunking, fingerprints and the
BM25 index are built as usual, and queries are always embedded live.

Vectors are keyed by a hash of the exact text the pipeline embeds, so a passage that
changed (a new corpus, other chunking settings) is simply embedded again. The file records
the model, dimensions and document prefix it was made with, and is ignored, with a
warning, for any other: a vector from another model would be silently wrong.

Format: gzipped JSON, ``{"format": 1, "model", "dimensions", "document_prefix",
"vectors": {sha256(text): base64 of little-endian float32}}``.
"""

import base64
import gzip
import hashlib
import json
import sys
from array import array
from collections.abc import Sequence
from pathlib import Path

from hybrid_rag.domain.models import TokenUsage
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.providers.base import EmbeddingProvider, Embeddings

log = get_logger("hybrid_rag.vector_file")

FORMAT = 1


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pack(vector: Sequence[float]) -> str:
    values = array("f", vector)
    if sys.byteorder != "little":
        values.byteswap()
    return base64.b64encode(values.tobytes()).decode("ascii")


def _unpack(data: str, dimensions: int) -> list[float]:
    values = array("f")
    values.frombytes(base64.b64decode(data))
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) != dimensions:
        raise ValueError(f"a vector has {len(values)} values, not {dimensions}")
    return values.tolist()


class VectorFileError(ValueError):
    """The file is unreadable, or was made with another model."""


def save_vectors(
    path: Path,
    vectors: dict[str, list[float]],
    *,
    model: str,
    dimensions: int,
    document_prefix: str = "",
) -> None:
    payload = {
        "format": FORMAT,
        "model": model,
        "dimensions": dimensions,
        "document_prefix": document_prefix,
        "vectors": {key: _pack(vectors[key]) for key in sorted(vectors)},
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0: the same vectors always make the same bytes, so a rebuild with nothing
    # changed leaves the file (and the repository) as it was.
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


def load_vectors(
    path: Path, *, model: str, dimensions: int, document_prefix: str = ""
) -> dict[str, list[float]]:
    """The file's vectors, if it was made with this model; raises :class:`VectorFileError`."""
    try:
        payload = json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, EOFError, ValueError) as exc:
        raise VectorFileError(f"can't read {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise VectorFileError(f"{path} is not a vector file this version can read")
    made_with = (payload.get("model"), payload.get("dimensions"), payload.get("document_prefix"))
    if made_with != (model, dimensions, document_prefix):
        raise VectorFileError(
            f"{path} was made with {made_with[0]} at {made_with[1]} dimensions "
            f"(document prefix {made_with[2]!r}), not {model} at {dimensions} "
            f"(document prefix {document_prefix!r})"
        )
    try:
        return {key: _unpack(data, dimensions) for key, data in payload["vectors"].items()}
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise VectorFileError(f"{path} is damaged: {exc}") from exc


class PrecomputedEmbedder:
    """Answers ``embed_documents`` from known vectors; the rest goes to ``inner``.

    With ``record=True``, vectors ``inner`` computes are added, which is how a file is
    built. Queries always go to ``inner``.
    """

    def __init__(
        self,
        inner: EmbeddingProvider,
        vectors: dict[str, list[float]] | None = None,
        *,
        record: bool = False,
    ) -> None:
        self._inner = inner
        self.vectors: dict[str, list[float]] = vectors if vectors is not None else {}
        self._record = record
        self.hits = 0
        self.misses = 0
        self.seen: set[str] = set()  # every passage asked for, found or not

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed_documents(self, texts: Sequence[str]) -> Embeddings:
        keys = [text_key(t) for t in texts]
        self.seen.update(keys)
        missing = [i for i, key in enumerate(keys) if key not in self.vectors]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if not missing:
            return Embeddings(
                vectors=[list(self.vectors[key]) for key in keys],
                usage=TokenUsage(model=self.model),
            )
        fresh = await self._inner.embed_documents([texts[i] for i in missing])
        computed = dict(zip(missing, fresh.vectors, strict=True))
        if self._record:
            for i, vector in computed.items():
                self.vectors[keys[i]] = list(vector)
        vectors = [
            list(computed[i]) if i in computed else list(self.vectors[key])
            for i, key in enumerate(keys)
        ]
        return Embeddings(vectors=vectors, usage=fresh.usage)

    async def embed_query(self, text: str) -> Embeddings:
        return await self._inner.embed_query(text)

    async def aclose(self) -> None:
        closer = getattr(self._inner, "aclose", None)
        if closer is not None:
            await closer()


def with_vector_file(
    inner: EmbeddingProvider, path: Path, *, document_prefix: str = ""
) -> EmbeddingProvider:
    """``inner``, answering from ``path`` where it can; ``inner`` alone if the file is
    missing, unreadable or for another model."""
    if not path.is_file():
        log.warning("vector_file.missing", path=str(path))
        return inner
    try:
        vectors = load_vectors(
            path, model=inner.model, dimensions=inner.dimensions, document_prefix=document_prefix
        )
    except VectorFileError as exc:
        log.warning("vector_file.ignored", path=str(path), reason=str(exc))
        return inner
    log.info("vector_file.loaded", path=str(path), vectors=len(vectors))
    return PrecomputedEmbedder(inner, vectors)
