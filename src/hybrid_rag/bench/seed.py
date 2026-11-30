"""A large synthetic corpus for load tests (``hybrid-rag bench seed``).

Latency in Postgres depends on index size, so a load test on the 32-document golden corpus
would flatter it. The seeder adds filler documents whose words are drawn from the real
corpus's vocabulary with its own frequency ranking (Zipf-like), so BM25 posting lists and
the vector index look like a real collection's. Each section is one chunk.
"""

import asyncio
import random
from collections import Counter
from collections.abc import Callable, Sequence

from hybrid_rag.domain.models import ChunkingConfig, DocumentIn, IngestOutcome
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.text import word_tokens


def vocabulary(texts: Sequence[str], size: int = 2000) -> tuple[list[str], list[float]]:
    """The most frequent words of ``texts`` and Zipf weights (1/rank) for drawing them."""
    counts = Counter(w for t in texts for w in word_tokens(t) if w.isalpha() and len(w) > 1)
    words = [w for w, _ in counts.most_common(size)]
    return words, [1.0 / (rank + 1) for rank in range(len(words))]


def synthetic_documents(
    n: int,
    sections: int,
    words: Sequence[str],
    weights: Sequence[float],
    *,
    seed: int = 7,
    section_words: tuple[int, int] = (60, 140),
) -> list[DocumentIn]:
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        parts = []
        for s in range(sections):
            length = rng.randint(*section_words)
            body = rng.choices(words, weights=weights, k=length)
            sentences = [
                " ".join(body[j : j + 12]).capitalize() + "." for j in range(0, length, 12)
            ]
            parts.append(f"## Section {s + 1}\n\n" + " ".join(sentences))
        docs.append(
            DocumentIn(doc_id=f"synthetic-{i:06d}", title=f"Synthetic {i}", text="\n\n".join(parts))
        )
    return docs


async def seed_documents(
    pipeline: IngestionPipeline,
    docs: Sequence[DocumentIn],
    chunking: ChunkingConfig,
    *,
    concurrency: int = 8,
    on_progress: Callable[[int], None] | None = None,
) -> list[IngestOutcome]:
    """Ingest ``docs`` through the normal pipeline, ``concurrency`` documents at a time."""
    slots = asyncio.Semaphore(concurrency)
    done = 0
    outcomes: list[IngestOutcome] = []

    async def one(doc: DocumentIn) -> None:
        nonlocal done
        async with slots:
            outcomes.extend(await pipeline.ingest([doc], chunking))
        done += 1
        if on_progress is not None and done % 500 == 0:
            on_progress(done)

    await asyncio.gather(*(one(d) for d in docs))
    return outcomes
