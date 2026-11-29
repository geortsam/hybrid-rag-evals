"""The full HTTP flow on the production storage backend."""

import httpx
import pytest

from hybrid_rag.api.app import create_app
from hybrid_rag.api.container import Container
from hybrid_rag.config import Settings
from hybrid_rag.generation.fake_llm import ExtractiveLLM
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.providers.fakes import HashingEmbedder, OverlapReranker
from hybrid_rag.storage.postgres import PostgresChunkStore
from tests.conftest import CORPUS, DIMS, PRICING_FILE

pytestmark = pytest.mark.pg


async def test_ingest_query_delete_on_postgres(pg_store: PostgresChunkStore) -> None:
    settings = Settings.model_validate(
        {
            "store": {"backend": "postgres"},
            "embedding": {"kind": "fake", "model": "fake-hashing", "dimensions": DIMS},
            "chunking": {"max_tokens": 64, "overlap_tokens": 8, "tokenizer": "regex"},
        }
    )
    container = Container.assemble(
        settings,
        store=pg_store,
        embedder=HashingEmbedder(DIMS),
        reranker=OverlapReranker(),
        llm=ExtractiveLLM(),
        pricing=PriceTable.load(PRICING_FILE),
    )
    transport = httpx.ASGITransport(app=create_app(container=container))
    async with httpx.AsyncClient(transport=transport, base_url="http://pg") as client:
        docs = [d.model_dump(mode="json") for d in CORPUS]
        r = await client.post("/v1/ingest?wait=true", json={"documents": docs})
        assert {d["status"] for d in r.json()["documents"]} == {"created"}
        r = await client.post("/v1/ingest?wait=true", json={"documents": docs})
        assert {d["status"] for d in r.json()["documents"]} == {"unchanged"}

        q = {"question": "What does error E-4012 mean?"}
        body = (await client.post("/v1/query", json=q)).json()
        assert body["answer"]["abstained"] is False
        assert [c["key"] for c in body["answer"]["citations"]] == ["errors:c0000"]
        assert "E-4012" in body["answer"]["text"]

        assert (await client.delete("/v1/documents/errors")).status_code == 204
        body = (await client.post("/v1/query", json=q)).json()
        assert body["answer"]["abstained"] is True
        assert (await client.get("/readyz")).json()["chunks"] == await pg_store.count_chunks()
