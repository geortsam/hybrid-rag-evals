# Hybrid RAG with grounded citations and an evaluation harness

[![CI](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml?query=branch%3Amain)

A retrieval-augmented generation service that **only answers what its documents support**,
and an evaluation harness that measures whether it does. Every sentence of an answer cites
the passage it came from, every citation is checked against the passages the model was
actually shown, and when the evidence is not there the system says so instead of guessing.

**Try it: [hybrid-rag-evals.vercel.app](https://hybrid-rag-evals.vercel.app)**. The live
demo answers questions about Orbitra, a fictional SaaS product, from its 32 documents, using
real models. Anyone can ask up to 10 questions a minute, and follow-up questions work. After
a quiet spell, the first question waits a few seconds while a new instance starts. Questions
are not logged, and the address of an answer (`/#q=…`) can be shared to ask it again
([how it is deployed](docs/operations.md#public-demo-on-vercel)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ui-night.webp">
  <img src="docs/images/ui-light.webp" alt="The web page answering a two-part question about an expired API token. Each sentence carries numbered citation marks; the second sentence is highlighted, and a line runs from it to the passage it cites in the list on the right, which shows which of the question's parts found each passage.">
</picture>

*The page the API serves at `/`, answering with real models. Pointing at a sentence draws
a line to each passage it cites. It has a light and a night theme; GitHub shows the one that
matches yours.*

## Results at a glance

A 156-question golden set built around the ways RAG fails: superseded documents, exceptions,
tables, arithmetic, false premises, prompt injection and near-miss distractors. Thresholds
were tuned on the dev split; these are the 91 held-out test questions. All three models share
one retrieval stack, and a model from another family (Gemini 3.8 Flash), itself checked
against hand-labelled claims, judges groundedness.

| | Claude Sonnet 5.5 | Claude Haiku 5.5 | Llama 3.1 8B |
|---|---|---|---|
| Answer fact hit rate | 0.984 | **1.000** | 0.885 |
| Groundedness (judge) | **0.982** | 0.917 | 0.958 |
| Abstention accuracy | **0.989** | **0.989** | 0.934 |
| False abstention rate | 1.6% | **0%** | 6.6% |
| Injected claims repeated (3 questions) | 0 | 0 | 0 |
| Cost per question | $0.0048 | $0.0018 | $0.0017 |

Retrieval, shared by all three: Recall@1 / @5 / @10 of 0.852 / 0.992 / 1.000, MRR 0.964.
Every model response and judge verdict is recorded, so the numbers replay exactly, for free
and without a key:

```bash
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/openrouter-sonnet-5.5.yaml
```

Per-category numbers and what they show, including how an 8B model repeated a planted claim
*with a valid citation*, are in [Evaluation](docs/evaluation.md#benchmark-results).

**Latency:** p50 2.0–2.1 s with these real models. Load tests on Postgres with 100k chunks:
one API process serves 96 requests/s at p95 2.2 s once tuned for hosted models, and sheds
overload with fast 503s instead of falling over. The load tests found and fixed a BM25 query
that read the whole table, and a Docker setting that broke large index builds
([Performance](docs/performance.md)).

## What it does

**Answers you can check**
- **Hybrid retrieval**: dense vectors (pgvector HNSW) and BM25 (ParadeDB `pg_search`), fused
  with Reciprocal Rank Fusion and reranked by a cross-encoder. Optionally, a question that
  needs several facts is split into separate searches, so one half of it cannot crowd the
  other half's passage out of the context.
- **Strict inline citations** in the form `[doc_id:chunk_id]`, checked against the passages
  the model was shown. Unsupported sentences and invented ids are removed, after one repair
  call asks the model to cite or delete them.
- **Explicit abstention** when retrieval confidence is below a calibrated threshold, when the
  model declines, or when nothing survives the citation check.
- **Source trust tiers**: `community` documents stay out of answers unless a request opts in,
  while everything stays searchable.
- **Follow-up questions**: given the earlier turns, the model rewrites a follow-up such as
  "and how is it priced?" into a question that stands alone, which is then searched and
  answered from sources like any other. The conversation never reaches the answer prompt.
- **Streaming** over server-sent events, one *verified* sentence at a time, so a client never
  shows text it has to take back.
- **A web page** at `/` that streams answers, ties each sentence to its passages, explains
  every abstention, and shows each stage's time and cost. When a question was searched in
  parts, each passage shows which part found it. Follow-ups, light and night themes,
  shareable links, no build step, no third-party code, and a strict Content-Security-Policy,
  covered by browser tests in headless Chromium.

**Evidence that it works**
- **An evaluation harness**: Recall@k, MRR, judged and lexical groundedness, citation
  precision, answer facts, forbidden content, abstention, latency and cost.
- **Golden sets labelled with verbatim evidence quotes**, so labels survive re-chunking, with
  a dev/test split. The judge is scored against labelled claims before its numbers are used.
- **Record and replay** of every model call; CI runs the offline quality gates on every change.
- **Load tests** with an open-loop generator that measures from each request's scheduled send
  time, stand-in models with measured latency, and a spending cap for real-model runs.

**Production plumbing**
- **Background ingestion** on a Postgres job queue (`FOR UPDATE SKIP LOCKED`): priorities,
  progress document by document, leases, retries with backoff, a dead-letter list, any
  number of workers.
- **API keys** with scopes, hashed at rest, and per-key rate limits. For a public demo,
  anyone can be allowed to ask, limited per visitor, while changing documents still needs a
  key.
- **Tenants**: each key and document belongs to one, and every store query filters by it, so
  one customer never sees another's documents.
- **Zero-downtime embedding model switches**, with a smoke test before the switch and instant
  rollback. Models up to 4,000 dimensions; above 2,000, the index uses half precision.
- **Structured JSON telemetry**: per-stage latency, tokens and cost per model, abstention
  reasons, what the citation check found.
- **Pluggable models**: any OpenAI-compatible endpoint (Ollama, vLLM, TGI, LiteLLM, OpenAI),
  the Anthropic API, local or HTTP cross-encoders, and deterministic offline fakes.

Python 3.11+, FastAPI, Pydantic v2, `mypy --strict`, 574 tests: 505 offline in about 13 s,
60 against a real Postgres, 8 in a browser, and one that downloads a tokenizer.

## Quickstart

### 1. Fully offline (about 30 s, nothing to download beyond pip)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # 505 tests, offline, ~13 s
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/offline-v2.yaml
```

Serve the API on deterministic fakes with the demo corpus loaded, then open
<http://localhost:8000> and ask it something, or ask from a second terminal:

```bash
export HRAG_EMBEDDING__KIND=fake HRAG_EMBEDDING__DIMENSIONS=256 HRAG_RERANKER__KIND=fake \
       HRAG_LLM__KIND=fake HRAG_CHUNKING__TOKENIZER=regex
hybrid-rag serve --port 8000 --ingest evals/corpus/orbitra

# in a second terminal
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question": "What does error ORB-4012 mean?"}' | jq -r '.answer.text'
```

```text
ORB-4012 means the API token has expired; create a new token in Settings > API tokens [errors:c0000]. ORB-5000 is an unexpected internal error [errors:c0003].
```

A test pins this output. The second sentence is *grounded* but not *relevant*: the extractive
stand-in quoted a cited sentence that merely overlaps the question. The citation check passes
it, because it is faithfully cited; the evaluation catches it as lower citation precision.
The full response, streaming and errors are in the [API reference](docs/api.md).

### 2. Local models + Postgres (Docker, Ollama)

```bash
cp .env.example .env                                 # defaults point at Ollama on :11434
ollama pull nomic-embed-text && ollama pull llama3.1:8b
pip install -e ".[rerank-local]"                     # cross-encoder (pulls torch)
docker compose up -d db                              # ParadeDB = Postgres + pgvector + pg_search
HRAG_STORE__BACKEND=postgres hybrid-rag db migrate
HRAG_STORE__BACKEND=postgres hybrid-rag ingest evals/corpus/orbitra
HRAG_STORE__BACKEND=postgres hybrid-rag serve
```

Or run everything in containers: `docker compose up -d` (db → migrate → api and an ingest
worker), adding `--profile local-llm` to start Ollama too. The containerised API requires API
keys; create one with `docker compose run --rm migrate hybrid-rag keys create --name me --scope admin`.
[Operations](docs/operations.md#deployment) describes each service.

### 3. Cloud models

[OpenRouter](https://openrouter.ai) covers all three roles with one key: embeddings, a Cohere
reranker (`HRAG_RERANKER__KIND=http`, `API_STYLE=cohere`) and chat. The configs in
[`evals/configs/openrouter-*.yaml`](evals/configs) pin the models and URLs; put the key in
`.env` as `HRAG_EMBEDDING__API_KEY`, `HRAG_RERANKER__API_KEY` and `HRAG_LLM__API_KEY`.

Any other OpenAI-compatible service works by setting `HRAG_LLM__BASE_URL`, `HRAG_LLM__MODEL`
and `HRAG_LLM__API_KEY`, and the same for `HRAG_EMBEDDING__*`. For Anthropic, set
`HRAG_LLM__KIND=anthropic` and `pip install -e ".[anthropic]"`. OpenAI reasoning models need
`HRAG_LLM__MAX_TOKENS_PARAM=max_completion_tokens`.

> **Windows note:** psycopg's async driver cannot use Windows' default Proactor event loop.
> `hybrid-rag serve` and every CLI command start a selector loop for you. Plain
> `uvicorn ... --factory` is fine on Linux and in Docker.

### 4. Public demo on Vercel

The live demo is this repository deployed as is: [`vercel_app.py`](vercel_app.py) is the
entrypoint, and [`vercel.json`](vercel.json) and [`.vercelignore`](.vercelignore) configure
the function. To run your own:

1. Import the repository in Vercel; it detects FastAPI.
2. Add one environment variable, `OPENROUTER_API_KEY`. Use a key of its own with a credit
   limit set on OpenRouter: that limit is what caps spending.
3. Deploy. Every push to `main` deploys again.
4. Optional: add a [firewall rule](docs/operations.md#public-demo-on-vercel), so the limit
   per visitor holds across function instances. The live demo has one.

Each instance loads the Orbitra v2 corpus into the in-memory store at startup, with the
passages' vectors made ahead of time ([`evals/vectors/`](evals/vectors); rebuild them with
`python vercel_app.py` after changing the corpus), and answers with the benchmark's Haiku
setup. Anyone may ask, 10 questions a minute per visitor; no API
key is configured, so nobody can add or delete documents. Any `HRAG_*` variable set in the
project overrides the entrypoint's defaults ([Operations](docs/operations.md#public-demo-on-vercel)).

## Architecture

```mermaid
flowchart LR
    subgraph API["FastAPI (api/)"]
        MW["RequestContext middleware<br/>request id · access log"]
        R1["POST /v1/ingest<br/>(202 + job)"]
        R2["POST /v1/query<br/>(+ /stream: SSE)"]
        R3["POST /v1/retrieve"]
        UI["GET /<br/>web page (ui/)"]
    end

    subgraph ING["ingestion/"]
        N["normalize + fingerprint"] --> C["structure-aware chunker"] --> E1["embed passages<br/>(title > section header)"]
    end

    subgraph RET["retrieval/"]
        Q["embed query"] --> D["dense top-k<br/>HNSW cosine"]
        L["BM25 top-k"]
        D --> F["RRF fusion"]
        L --> F
        F --> X["cross-encoder rerank"]
    end

    subgraph GEN["generation/"]
        G1{"pre-generation<br/>gate"} -->|pass| P["budgeted, injection-hardened prompt"]
        P --> LLM["LLM"] --> V["citation verifier"]
        G1 -->|abstain| AB["Insufficient evidence ..."]
        V -->|nothing verifiable| AB
    end

    subgraph STORE["storage/"]
        PG[("PostgreSQL<br/>pgvector + pg_search")]
        MEM[("in-memory<br/>exact cosine + BM25")]
    end

    MW --> R1 & R2 & R3 & UI
    R1 --> JQ[("ingest_jobs<br/>queue")] --> WK["worker(s)<br/>SKIP LOCKED · lease"] --> ING --> STORE
    R2 --> RET
    R3 --> RET
    RET <--> STORE
    X --> G1
    V --> OUT["GroundedAnswer<br/>+ sources + trace"]

    subgraph PROV["providers/ (interfaces + adapters)"]
        EP["EmbeddingProvider"]
        RR["Reranker"]
        LP["LLMProvider"]
    end
    E1 -.-> EP
    Q -.-> EP
    X -.-> RR
    LLM -.-> LP
```

How a query flows, the repository layout and the design decisions behind it are in
[Design](docs/design.md).

## Documentation

| Page | What is there |
|---|---|
| [API](docs/api.md) | Endpoints, responses and errors, streaming, how answers are verified and when the system abstains, authentication, the web page. |
| [Operations](docs/operations.md) | Deployment, the public demo on Vercel, configuration, ingestion jobs, switching embedding models, logs and alerts, the security model. |
| [Evaluation](docs/evaluation.md) | The harness, golden sets, metrics, the judge and how far to trust it, cassettes, full benchmark results and findings. |
| [Performance](docs/performance.md) | Load-test results, what limited throughput and how each limit was removed, real-model latency, sizing a deployment. |
| [Design](docs/design.md) | How a query flows, repository layout, design decisions, testing. |

## Limitations

- Rate limits are kept per API replica. With N replicas, a key can make up to N times its
  rate; a shared limiter (Redis, Postgres) fits behind the `RateLimiter` protocol. Keys do
  not expire on their own (revoke and recreate to rotate them).
- Tenants isolate documents, keys and jobs, but BM25 term statistics are computed across
  all of them, so one tenant's documents shift another's lexical scores slightly. There are
  no per-document permissions within a tenant.
- Follow-ups are resolved from at most the last 4 turns, and only the question carries over:
  the passages behind earlier answers are not searched again unless the rewritten question
  finds them. The golden sets have no multi-turn questions, so the rewrite is covered by
  tests but not yet measured.
- The Vercel demo keeps its index in memory, so a new instance still chunks the corpus (and
  downloads its tokenizer) before its first answer; only the embedding is done ahead of
  time. Its per-visitor limit is enforced by a Vercel firewall rule, which counts per IP
  address and per region, so many addresses together can still ask a lot: the credit limit
  on the OpenRouter key is the real cap on spending.
- Browser tests run in Chromium only, not Firefox or Safari.
- Streams cannot be resumed: there are no event ids or `Last-Event-ID`, so a dropped
  connection means asking again. A citation repair replaces the streamed answer in one
  `revised` event rather than sentence by sentence. The eval harness measures the plain
  path; the streamed answer is the same by construction and by test.
- A model switch re-embeds the whole corpus, and while two spaces exist every ingest
  embeds twice. Models above 4,000 dimensions need shortening first (Matryoshka). Two
  backfills of one space at once are safe but pay twice.
- Ingest jobs carry their documents in the queue row, so very large batches load the
  database. Priorities have no aging, so a steady stream of urgent jobs can hold back
  the rest.
- Trust is a per-document label set at ingest; nothing classifies pages automatically. With
  `include_community` on, an 8B model still repeats a planted claim (1 of 3 cases), so the
  opt-in suits browsing-style use, not answers users will act on.
- The golden sets and the judge's labelled claims were written by one person, the same one
  who wrote the corpus, and have not been independently reviewed. Per-category test samples
  are small (3–14 questions), so per-category numbers are indicative.
- The judge scored 60 of 60 labelled claims. That is a ceiling, not proof: the next step is
  labelling sentences from real answers, where the judge's disagreements live.
- Load tests ran on one Windows desktop, with the load generator on the same machine; real-model
  load stopped at 4 requests/s to stay within budget. Per-process figures on Linux will
  differ.
- Lexical groundedness misses most unsupported claims (13 of 32 caught) and is kept only as a
  deterministic regression signal.

## Roadmap

In order of priority:

1. **A shared rate limiter** (Postgres or Redis) behind the existing `RateLimiter` protocol,
   so limits hold across replicas, and the public demo's per-visitor limit across instances.
2. **Independent labels.** A second annotator for the golden sets, and judge-check claims
   taken from real answers, where the judge's disagreements live. Add multi-turn questions,
   to measure follow-up rewriting.
3. **Cut the network time in front of generation.** Query embedding and reranking take about
   0.85 s over the network before the model starts, which is why streaming barely shortens
   time to first sentence. A self-hosted embedder and cross-encoder would cut it, and the
   reranker is also 90% of the cost.
4. **Smaller items:** request body limits in the app, key expiry, resumable streams (event
   ids), per-document permissions within a tenant, aging for job priorities, and splitting
   only questions that look multi-part, to spare the rest the split call's 0.7 s.

## License

[MIT](LICENSE)
