"""Vercel entrypoint: the public demo, on the in-memory store with real models.

Every function instance starts empty and ingests the Orbitra v2 corpus at startup, then
answers through OpenRouter. The passages' vectors ship with the function
(``evals/vectors/``), so a cold start embeds nothing; a passage missing from the file (after
a corpus or chunking change) is embedded live, just more slowly. Rebuild the file with
``python vercel_app.py`` (it reads the OpenRouter key from ``.env``).
Anyone may ask, within a limit per visitor; adding or deleting documents needs an API key,
and none is configured, so the corpus cannot be changed.

The one secret is ``OPENROUTER_API_KEY``, set in the Vercel project's environment
variables. Any ``HRAG_*`` variable set there overrides the defaults below. Locally:
``uvicorn vercel_app:app`` with the key in the environment.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # whether or not the package was installed

CORPUS = ROOT / "evals" / "corpus" / "orbitra_v2"
VECTORS = ROOT / "evals" / "vectors" / "orbitra_v2.text-embedding-3-small.json.gz"

EXAMPLES = [
    "My requests fail with ORB-4012. Who can create a replacement token?",
    "Which plan do I need for SAML SSO, and how is that plan priced?",
    "Can a workspace's region be changed after it is created?",
    "A Pro workspace ingests 50.5 million events in a month. How much overage is charged?",
    "What does error ORB-4044 mean?",
]

DEMO = {
    "HRAG_PRICING_FILE": str(ROOT / "config" / "pricing.yaml"),
    # Models, as in evals/configs/openrouter-haiku-5.5.yaml, with question splitting on.
    "HRAG_EMBEDDING__KIND": "openai_compatible",
    "HRAG_EMBEDDING__BASE_URL": "https://openrouter.ai/api/v1",
    "HRAG_EMBEDDING__MODEL": "openai/text-embedding-3-small",
    "HRAG_EMBEDDING__DIMENSIONS": "1536",
    "HRAG_EMBEDDING__VECTOR_FILE": str(VECTORS),
    "HRAG_RERANKER__KIND": "http",
    "HRAG_RERANKER__API_STYLE": "cohere",
    "HRAG_RERANKER__BASE_URL": "https://openrouter.ai/api",
    "HRAG_RERANKER__MODEL": "cohere/rerank-v3.5",
    "HRAG_LLM__KIND": "openai_compatible",
    "HRAG_LLM__BASE_URL": "https://openrouter.ai/api/v1",
    "HRAG_LLM__MODEL": "anthropic/claude-haiku-5.5",
    "HRAG_LLM__SEED": "7",
    "HRAG_CHUNKING__TOKENIZER": "cl100k_base",
    "HRAG_CHUNKING__MAX_TOKENS": "300",
    "HRAG_CHUNKING__OVERLAP_TOKENS": "40",
    "HRAG_ABSTENTION__MIN_RERANK_SCORE": "0.15",
    "HRAG_GENERATION__DECOMPOSE_QUESTIONS": "true",
    "HRAG_GENERATION__MAX_CONCURRENCY": "32",
    # Open for questions, closed for changes. Vercel overwrites x-real-ip with the caller's
    # address, so a visitor cannot pick their own limit.
    "HRAG_AUTH__ENABLED": "true",
    "HRAG_AUTH__PUBLIC_QUERY": "true",
    "HRAG_AUTH__PUBLIC_REQUESTS_PER_MINUTE": "10",
    "HRAG_AUTH__CLIENT_IP_HEADER": "x-real-ip",
    "HRAG_INGEST__API_WORKER": "false",
    "HRAG_UI__EXAMPLE_QUESTIONS": json.dumps(EXAMPLES),
}
for name, value in DEMO.items():
    os.environ.setdefault(name, value)

# One OpenRouter key covers all three roles.
if openrouter_key := os.environ.get("OPENROUTER_API_KEY"):
    for role in ("EMBEDDING", "RERANKER", "LLM"):
        os.environ.setdefault(f"HRAG_{role}__API_KEY", openrouter_key)

from hybrid_rag.api.app import create_app  # noqa: E402  (settings come from the environment)

app = create_app(preload=[CORPUS])

if __name__ == "__main__":
    from hybrid_rag.cli import app as cli

    cli(["vectors", "build", str(CORPUS), "--out", str(VECTORS)])
