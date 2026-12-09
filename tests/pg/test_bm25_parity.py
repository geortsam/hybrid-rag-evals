"""BM25 parity between ParadeDB (pg_search) and the in-memory index, on the golden set.

The two implementations quantise document lengths and tokenise slightly differently, so
exact score equality is not expected. What matters is that rankings, and the metrics built
on them, agree. Measured on the pinned ParadeDB image (2026-11-29): top-1 agreement 1.000,
top-5 overlap 0.948, top-10 overlap 0.983, and an identical end-to-end eval summary. The
thresholds below leave a little slack so a deliberate image upgrade fails loudly on a real
ranking change, not on noise.
"""

import pytest

from hybrid_rag.evals.config_file import load_eval_config
from hybrid_rag.evals.dataset import load_dataset
from hybrid_rag.evals.runner import run_eval
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.providers.fakes import HashingEmbedder
from hybrid_rag.storage.memory import InMemoryChunkStore
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS, REPO_ROOT

pytestmark = pytest.mark.pg

DATASET = REPO_ROOT / "evals" / "datasets" / "golden_v1.yaml"
OFFLINE = REPO_ROOT / "evals" / "configs" / "offline.yaml"


def _overlap(a: list[str], b: list[str], k: int) -> float:
    depth = min(k, len(a), len(b))
    return len(set(a[:k]) & set(b[:k])) / depth if depth else 1.0


async def test_lexical_rankings_agree_on_the_golden_set(pg_store: PostgresChunkStore) -> None:
    corpus = load_dataset(DATASET)
    chunking = load_eval_config(OFFLINE).settings.chunking
    mem = InMemoryChunkStore()
    for store in (pg_store, mem):
        await IngestionPipeline(store, HashingEmbedder(DIMS), chunking).ingest(corpus.documents)

    top1, at5, at10 = [], [], []
    for example in corpus.dataset.examples:
        pg = [
            h.chunk.key
            for h in await pg_store.lexical_search(example.question, 10, tenant="default")
        ]
        ref = [
            h.chunk.key for h in await mem.lexical_search(example.question, 10, tenant="default")
        ]
        top1.append(pg[:1] == ref[:1])
        at5.append(_overlap(pg, ref, 5))
        at10.append(_overlap(pg, ref, 10))

    n = len(corpus.dataset.examples)
    assert sum(top1) / n >= 0.95
    assert sum(at5) / n >= 0.90
    assert sum(at10) / n >= 0.95


async def test_end_to_end_metrics_match_the_in_memory_backend(
    pg_store: PostgresChunkStore,
) -> None:
    corpus = load_dataset(DATASET)
    cfg = load_eval_config(OFFLINE)
    mem = await run_eval(corpus, cfg.settings, cfg.eval, cfg.gate)
    pg = await run_eval(corpus, cfg.settings, cfg.eval, cfg.gate, store=pg_store)
    for k in cfg.eval.k_values:
        assert pg.summary.recall_at_k[k] == pytest.approx(mem.summary.recall_at_k[k], abs=0.02)
    assert pg.summary.mrr == pytest.approx(mem.summary.mrr, abs=0.02)
    assert pg.summary.abstention.accuracy == pytest.approx(
        mem.summary.abstention.accuracy, abs=0.03
    )
    assert pg.summary.gate_passed
