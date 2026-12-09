import json

import pytest
from typer.testing import CliRunner

from hybrid_rag._async import run
from hybrid_rag.cli import app
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import DIMS, REPO_ROOT
from tests.pg.conftest import EMBED_MODEL

pytestmark = pytest.mark.pg


def test_bench_seed_fills_postgres_and_rebuilds_the_index(
    migrated_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {
        "HRAG_STORE__BACKEND": "postgres",
        "HRAG_DATABASE__URL": migrated_url,
        "HRAG_EMBEDDING__KIND": "fake",
        "HRAG_EMBEDDING__MODEL": EMBED_MODEL,
        "HRAG_EMBEDDING__DIMENSIONS": str(DIMS),
        "HRAG_CHUNKING__TOKENIZER": "regex",
        "HRAG_LOG_JSON": "false",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    corpus = REPO_ROOT / "evals" / "corpus" / "orbitra"
    result = CliRunner().invoke(
        app, ["bench", "seed", "--docs", "20", "--sections", "3", "--corpus", str(corpus)]
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    assert summary["documents"] == 9 + 20

    async def check() -> tuple[int, bool]:
        store = await PostgresChunkStore.connect(migrated_url, max_size=1)
        try:
            synthetic = await store.count_chunks("synthetic-000019", tenant="default")
            return synthetic, (await store.space_status(1)).complete
        finally:
            await store.close()

    synthetic, complete = run(check())
    assert synthetic == 3 and complete  # one chunk per section; index rebuilt and valid
    assert summary["chunks"] > 20 * 3
