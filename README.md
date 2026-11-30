# Hybrid RAG with grounded citations and an evaluation harness

[![CI](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml?query=branch%3Amain)

A retrieval-augmented generation service that **only answers what its documents support**:

- **Hybrid retrieval**: dense vectors (pgvector HNSW) and BM25 (ParadeDB `pg_search`), fused with
  Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Strict inline citations** in the form `[doc_id:chunk_id]`. Each one is checked against the
  passages the model was actually shown; unsupported sentences and invented ids are removed.
- **Streaming answers** over server-sent events. Each sentence is sent as soon as it passes
  the citation check, so nothing a client shows ever has to be taken back.
- **Zero-downtime embedding model switches**: the new model fills in the background
  while the current one serves; the switch is one transaction after a completeness
  check and a smoke test, and rolling back is instant.
- **Background ingestion**: a Postgres job queue (`FOR UPDATE SKIP LOCKED`) with leases,
  retries with backoff, a dead-letter list and any number of workers. `?wait=true` keeps
  synchronous ingestion for small batches.
- **API keys with scopes and per-key rate limits**: keys are hashed at rest, managed from
  the CLI, and answer 401, 403 or 429 with `Retry-After`.
- **Source trust tiers**: documents are tagged `official` or `community` at ingest. Answers
  use only official sources unless a request opts in, while everything stays searchable.
- **Explicit abstention** (`Insufficient evidence in the provided documents`) when retrieval
  confidence is below a calibrated threshold, when the model declines, or when nothing survives
  citation checks.
- **A deterministic evaluation harness**: Recall@k, MRR, judged and lexical groundedness,
  citation precision, answer facts, forbidden content, abstention and p50/p95 latency. It runs
  on a 153-question golden set with a dev/test split, built around the cases where RAG fails:
  superseded docs, exceptions, tables, arithmetic, false premises, prompt injection and
  near-miss distractors. Groundedness is scored by a judge from a different model family,
  whose own accuracy is measured against hand-labelled claims. Real-model runs are recorded
  and replay exactly without a key, and CI runs the offline gates on every change.
- **Pluggable model providers**: any OpenAI-compatible endpoint (Ollama, vLLM, TGI, LiteLLM,
  OpenAI), the native Anthropic API, local or HTTP cross-encoders, and deterministic offline
  fakes that let the full stack run without a network.
- **Structured JSON telemetry** for every request: latency per stage, tokens per model,
  estimated cost, abstention reason, and what the citation check found.

Python 3.11+, FastAPI, Pydantic v2, `mypy --strict`, 468 tests (425 offline in about 12 s,
plus 43 against a real Postgres).

---

## Contents

1. [Architecture](#architecture)
2. [Quickstart](#quickstart)
3. [API](#api)
4. [Grounding and abstention semantics](#grounding-and-abstention-semantics)
5. [Evaluation harness](#evaluation-harness)
6. [Benchmark results](#benchmark-results)
7. [Configuration](#configuration)
8. [Observability](#observability)
9. [Testing](#testing)
10. [Design decisions](#design-decisions)
11. [Limitations and roadmap](#limitations-and-roadmap)
12. [License](#license)

---

## Architecture

```mermaid
flowchart LR
    subgraph API["FastAPI (api/)"]
        MW["RequestContext middleware<br/>request id · access log"]
        R1["POST /v1/ingest<br/>(202 + job)"]
        R2["POST /v1/query<br/>(+ /stream: SSE)"]
        R3["POST /v1/retrieve"]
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

    MW --> R1 & R2 & R3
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

### What happens to a query

```mermaid
sequenceDiagram
    autonumber
    participant U as Client
    participant A as API
    participant R as HybridRetriever
    participant S as ChunkStore
    participant M as Reranker
    participant G as Gate
    participant L as LLM
    participant V as Verifier

    U->>A: POST /v1/query {question}
    A->>R: retrieve(question, top_n)
    par dense branch
        R->>R: embed query
        R->>S: dense_search(vector, k=50)
    and lexical branch
        R->>S: lexical_search(text, k=50)
    end
    R->>R: RRF fuse → top 30
    R->>M: score(question, passages)
    M-->>R: relevance in [0, 1]
    R-->>A: candidates (full score lineage) + confidence
    A->>G: confidence ≥ min_rerank_score?
    alt below threshold / no candidates / reranker down
        G-->>U: abstained: low_retrieval_confidence (no LLM call, no cost)
    else pass
        A->>L: system rules + <source id="doc:chunk"> passages
        L-->>A: raw answer
        A->>V: verify against the prompt's context ids
        V-->>A: kept sentences + citations, or abstain
        opt sentences would be dropped for lacking a citation
            A->>L: answer + uncited sentences: cite or delete each
            L-->>A: repaired answer
            A->>V: same verification; kept only if it drops fewer
        end
        A-->>U: GroundedAnswer · sources · verification · trace
    end
```

### Repository layout

```
src/hybrid_rag/
├── domain/models.py         frozen Pydantic schemas: Chunk, ScoredChunk, GroundedAnswer, QueryTrace …
├── config.py                typed settings, every field an env var: HRAG_<SECTION>__<FIELD>
├── factory.py               composition root: settings → concrete adapters
├── ingestion/               normalisation, tokenizers, structure-aware chunking, idempotent pipeline
├── storage/                 ChunkStore protocol · in-memory BM25/cosine · Postgres · migration runner
├── spaces/                  embedding spaces: which model serves queries · switch (backfill, smoke test, activate)
├── retrieval/               RRF (pure function) · HybridRetriever with fail-open/fail-closed policy
├── generation/              prompt assembly · abstention gate · citation verifier · sentence releaser · answerer · fake LLMs
├── providers/               embedding / rerank / chat (and streaming) protocols + OpenAI-compat, Anthropic, cross-encoder
├── observability/           structlog JSON logging · per-stage timing · provider-reported or table cost
├── api/                     app factory · DI container · middleware · auth · error mapping · routes
├── auth/                    API keys (hashed) · key stores · per-key token-bucket limiter
├── jobs/                    ingest job queue (memory · Postgres SKIP LOCKED) · worker with leases and retries
└── evals/                   dataset integrity · metrics · groundedness · cassettes · runner · reports
evals/
├── corpus/orbitra/          v1: 9 docs about a fictional SaaS product
├── corpus/orbitra_v2/       v2: 32 docs incl. a stale FAQ, a legacy API page and two community pages
├── datasets/                golden_v1 (46 Qs) · golden_v2 (153 Qs, dev/test) · judge_calibration_v1 (60 claims)
├── configs/                 offline.yaml · offline-v2.yaml (CI gates) · openrouter-*.yaml · local-ollama.yaml
├── cassettes/               recorded real-model responses (replay = free, offline, exact)
└── baselines/               reference reports: offline (v1) · v1/ (retired) · v2/ (current)
migrations/                  0001 schema, HNSW + BM25 · 0002 trust · 0003 keys · 0004 jobs · 0005 embedding spaces
tests/                       unit/ · contract/ (shared store behaviour) · integration/ · pg/
```

---

## Quickstart

### 1. Fully offline (about 30 s, nothing to download beyond pip)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # 425 tests, offline, ~12 s
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/offline-v2.yaml
```

Run the API on deterministic fakes and ask it something:

```bash
export HRAG_EMBEDDING__KIND=fake HRAG_EMBEDDING__DIMENSIONS=256 HRAG_RERANKER__KIND=fake \
       HRAG_LLM__KIND=fake HRAG_CHUNKING__TOKENIZER=regex
hybrid-rag serve --port 8000
```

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

Or run everything in containers: `docker compose up -d` (db → migrate → api), adding
`--profile local-llm` to start Ollama too. The containerised API requires API keys; create
one with `docker compose run --rm migrate hybrid-rag keys create --name me --scope admin`.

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

---

## API

| Method & path | Purpose |
|---|---|
| `POST /v1/ingest` | Queue up to 256 documents: **202** with a job. `?wait=true` ingests within the request (200). Idempotent: unchanged documents are skipped without re-embedding. |
| `GET /v1/jobs/{job_id}`, `GET /v1/jobs?status=` | An ingest job's status and per-document outcomes; recent jobs, `status=failed` being the dead-letter list. |
| `POST /v1/query` | Grounded answer with citations, or an explicit abstention. |
| `POST /v1/query/stream` | The same answer as server-sent events, one verified sentence at a time. |
| `POST /v1/retrieve` | Retrieval only: scored candidates with dense, lexical, RRF and rerank lineage. |
| `GET` / `DELETE /v1/documents/{doc_id}` | Inspect or remove a document and all of its chunks. |
| `GET /healthz`, `GET /readyz` | Liveness, and readiness: the store answers and this replica can embed for the active embedding space. No key needed. |

```bash
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question": "What does error ORB-4012 mean?"}' | jq '.answer'
```

With auth on, add `-H "Authorization: Bearer $HRAG_KEY"`. This is the actual output
with the offline fakes (`HRAG_*__KIND=fake`) over `evals/corpus/orbitra`:

```json
{
  "text": "ORB-4012 means the API token has expired; create a new token in Settings > API tokens [errors:c0000]. ORB-5000 is an unexpected internal error [errors:c0003].",
  "citations": [
    { "doc_id": "errors", "chunk_id": "c0000", "key": "errors:c0000" },
    { "doc_id": "errors", "chunk_id": "c0003", "key": "errors:c0003" }
  ],
  "abstained": false,
  "abstention_reason": null
}
```

The second sentence shows the difference between *grounded* and *relevant*. The extractive
fake quoted a cited sentence that overlaps the question ("ORB", "error") but doesn't answer
it. Citation verification passes it, because it is faithfully cited. The eval harness catches
it as lower **citation precision**, which is why that metric is reported separately from
groundedness.

The full response also carries:

- `sources`: the passages shown to the model, each with a `cited` flag and its `trust` tier;
- `retrieval_confidence` and `degraded`: components skipped for this query;
- `verification`: what the citation checker removed or dropped;
- `trace`: per-stage timings, token usage and cost, unless `include_trace: false`.

Errors use one JSON shape `{request_id, error, detail}`. A model outage returns 503
`upstream_model_unavailable`. Internal details such as upstream URLs and SQL errors are logged
and never returned.

### Streaming answers

`POST /v1/query/stream` takes the same body as `/v1/query` and answers with server-sent
events. A sentence is sent only after it has passed the citation check, so a client can show
it straight away and never has to take it back:

```bash
curl -N localhost:8000/v1/query/stream -H "Authorization: Bearer $HRAG_KEY" \
  -H 'content-type: application/json' -d '{"question": "What does error ORB-4012 mean?"}'
```

The same question as above, with the offline fakes (passages and the `done` body shortened):

```text
event: retrieval
data: {"request_id": "d0add336…", "sources": [ …8 passages… ], "retrieval_confidence": 0.75, "degraded": [], "generating": true}

event: sentence
data: {"index": 0, "text": "ORB-4012 means the API token has expired; create a new token in Settings > API tokens [errors:c0000].", "citations": [{"doc_id": "errors", "chunk_id": "c0000", "key": "errors:c0000"}], "separator": ""}

event: sentence
data: {"index": 1, "text": "ORB-5000 is an unexpected internal error [errors:c0003].", "citations": [{"doc_id": "errors", "chunk_id": "c0003", "key": "errors:c0003"}], "separator": " "}

event: done
data: { …the same body as POST /v1/query… }
```

| Event | When | Data |
|---|---|---|
| `retrieval` | First, before the model is called | The passages the answer will be grounded in. `cited` is false until `done`. `generating: false` means the gate abstained and `done` follows at once. |
| `sentence` | Each time a sentence is final and cited | `index`, `text`, `citations`, and `separator` ("", " " or a newline): appending `separator + text` rebuilds `answer.text`. |
| `revised` | At most once, after the stream | A citation repair improved the answer. Its `answer` replaces everything streamed so far. |
| `done` | Last | Exactly the `POST /v1/query` response for the same model output. |
| `error` | Instead of `done` | `{request_id, error, detail}`, the usual error shape, if something fails after the stream started. |

- **What "final" means.** A sentence can still change after its full stop: a citation may
  follow it (`... days. [billing:c0000]`), or sit alone on the next line. So a sentence is
  released once the next one has started, and the last one comes with the end of the answer.
  Under `uncited_sentence_policy=reject`, one bad sentence voids the whole answer, so nothing
  is sent before the end.
- **The stream is the answer.** Released sentences are, by construction, the first sentences
  the full verification keeps. Tests check this on 22 hand-written edge cases and 600 random
  texts, each cut at random points (mid-word, mid-citation).
- **Errors before the first byte are real HTTP errors.** Retrieval runs before the response
  starts, so a store outage is still a 503 and a bad request still a 422. Auth and rate limits
  apply as on `/v1/query`, with the same `X-RateLimit-*` headers.
- **A client that goes away stops the model.** When the connection drops, the server closes
  the model stream at once instead of leaving it to garbage collection. Closing the upstream
  HTTP response is how OpenAI-compatible servers and the Anthropic API learn to stop
  generating, and billing.
- Providers without streaming still work: the whole answer arrives as one piece, then is
  verified and sent sentence by sentence. Responses carry `Cache-Control: no-cache` and
  `X-Accel-Buffering: no`, so nginx-style proxies pass events through instead of buffering
  them.

### Ingestion jobs

`POST /v1/ingest` puts the batch on a durable queue and returns **202** with a job:

```bash
curl -s localhost:8000/v1/ingest -H "Authorization: Bearer $HRAG_KEY" \
  -H 'content-type: application/json' -d @docs.json            # {"job_id": "...", "status": "queued", "status_url": "/v1/jobs/..."}
curl -s localhost:8000/v1/jobs/$JOB -H "Authorization: Bearer $HRAG_KEY"   # queued → running → succeeded, with per-document outcomes
```

`?wait=true` ingests within the request and returns the outcomes directly (200), which is
convenient for small batches and scripts.

```mermaid
stateDiagram-v2
    [*] --> queued: POST /v1/ingest
    queued --> running: worker claims (lease)
    running --> succeeded: pipeline done
    running --> queued: temporary error · backoff 2 s, 4 s, 8 s … (max 300 s)
    running --> failed: bad input, or attempts used up
    running --> running: lease expired · another worker takes over
    failed --> queued: hybrid-rag jobs retry
```

- **Claims never collide.** Workers claim with `FOR UPDATE SKIP LOCKED`, so any number of
  them can poll the same table. Scale with `docker compose up -d --scale worker=3`.
- **Crashes are recovered by leases.** A worker holds a lease (`HRAG_INGEST__LEASE_S`) and
  renews it every third of that time while it works. If the worker dies, the lease runs out and
  another worker takes the job. Every claim counts as an attempt, so a job that kills its worker
  every time still ends up failed instead of looping forever. Re-running a batch is safe,
  because unchanged documents are skipped by fingerprint.
- **Retries are for errors that can pass.** An embedding or database outage is retried with
  exponential backoff and jitter, up to `HRAG_INGEST__MAX_ATTEMPTS`. Bad input (`IngestError`)
  fails at once.
- **Failed jobs are a dead-letter list.** They stay in the table with their last error:
  `GET /v1/jobs?status=failed` or `hybrid-rag jobs list --status failed`, then
  `hybrid-rag jobs retry <id>` re-queues one with fresh attempts.
- **Where workers run.** By default a worker runs inside the API process
  (`HRAG_INGEST__API_WORKER=true`), so a single process, or the in-memory store, needs nothing
  else. docker-compose turns that off and runs a dedicated `worker` service (`hybrid-rag
  worker`). `/readyz` reports the queue depth and the age of the oldest waiting job.

### Authentication and rate limits

With `HRAG_AUTH__ENABLED=true` (the docker-compose default), every `/v1` route needs an API
key in `Authorization: Bearer <key>` or `X-API-Key`. Health checks stay open for probes.

| Scope | Routes |
|---|---|
| `query` | `POST /v1/query`, `POST /v1/query/stream`, `POST /v1/retrieve`, `GET /v1/documents/{id}` |
| `ingest` | `POST /v1/ingest`, `GET /v1/jobs`, `DELETE /v1/documents/{id}` |
| `admin` | everything |

```bash
hybrid-rag keys create --name web-app --scope query            # prints the key once
hybrid-rag keys create --name ci --scope ingest --rate-limit 600
hybrid-rag keys list                                           # names, prefixes, last use; never keys
hybrid-rag keys revoke 1a2b3c4d                                # by prefix or key_id; takes effect at once
hybrid-rag keys static --name edge --scope query               # a key for HRAG_AUTH__STATIC_KEYS (no database)
```

Keys look like `hrag_1a2b3c4d_…`. The 8-character prefix is a public handle, used in logs and
in `keys list`. Only a SHA-256 of the key is stored, and keys are compared in constant time.

| Status | `error` | When |
|---|---|---|
| 401 | `unauthorized` | No key, a malformed or unknown key, or a revoked key. Sent with `WWW-Authenticate: Bearer`. |
| 403 | `forbidden` | The key is valid but lacks the route's scope. |
| 429 | `rate_limited` | The key is over its rate. `Retry-After` says when to try again. |

Each key has a token bucket: `HRAG_AUTH__REQUESTS_PER_MINUTE` (default 60), which a key can
override, with bursts of up to `HRAG_AUTH__BURST` (default 20). Successful responses carry
`X-RateLimit-Limit` and `X-RateLimit-Remaining`.

### Switching embedding models

Vectors from different models cannot be compared, so a new embedding model means
re-embedding every chunk. Here that happens in the background while the current model keeps
serving, and the switch itself is one transaction:

```bash
# Every API replica and worker gets the new model next to the current one, e.g.
#   HRAG_EMBEDDING_NEXT__MODEL=text-embedding-3-small HRAG_EMBEDDING_NEXT__DIMENSIONS=1536
hybrid-rag embeddings create        # registers it as a "building" space; writes now fill it too
hybrid-rag embeddings backfill      # embeds the existing chunks, resumable; then builds its index
hybrid-rag embeddings activate 2    # checks, smoke-tests and switches; space 1 goes to standby
hybrid-rag embeddings activate 1    # rollback, instant
hybrid-rag embeddings drop 1        # once you are sure; then promote the new model to HRAG_EMBEDDING__*
hybrid-rag embeddings status        # each space: state, coverage, index, embedder configured here
```

```mermaid
stateDiagram-v2
    [*] --> building: embeddings create
    building --> active: embeddings activate (complete, index valid, smoke test)
    active --> standby: another space is activated
    standby --> active: embeddings activate (rollback)
    building --> [*]: embeddings drop
    standby --> [*]: embeddings drop
```

- **A space is a model, its size and its task prefixes.** Changing any of them is a new
  space. Vectors live in `chunk_embeddings`, one row per space and chunk, and each space has
  its own partial HNSW index, so spaces of different sizes share one table.
- **No write can skip a space.** Every ingest writes vectors for every live space in one
  transaction, and the store refuses a write that misses one: a space created mid-write
  makes the writer re-read the spaces and embed again. Writes hold a shared lock and space
  changes an exclusive one, so the completeness check at activation cannot race a write.
- **The backfill never overwrites.** It fills only chunks that still lack a vector; a
  document rewritten meanwhile already carries a fresher one. Stop and rerun it at any time.
  It reports tokens and estimated cost, then builds the index with `CREATE INDEX
  CONCURRENTLY` (writes are not blocked), replacing an index a failed build left invalid.
- **Activation is checked.** Every chunk must have a vector and the index must be valid.
  Then a smoke test searches for 50 sampled chunks by their own text in the new space;
  below 90% in the top 10, the switch is refused unless you pass `--force`. The current
  space's score is shown next to it. This catches a different model behind the URL or wrong
  prefixes before users do.
- **Replicas follow within seconds.** Each process re-reads the active space every
  `HRAG_SPACES__REFRESH_S` (5 s) and embeds queries with the matching model. A replica
  without an embedder for the active space answers from BM25 (`degraded: ["dense"]`) and
  returns 503 from `/readyz`, so the load balancer takes it out of rotation.
- **Rollback is instant.** The old space stays on standby and keeps receiving writes, so
  activating it again needs no backfill. When the new model has proven itself, drop the old
  space, set `HRAG_EMBEDDING__*` to the new model and remove `HRAG_EMBEDDING_NEXT__*`.
  `db migrate` accepts any live space in `HRAG_EMBEDDING__*` and refuses a model the
  database has no space for.
- **Upgrading.** Migration 0005 moves existing vectors into space 1 without re-embedding
  and records the prefixes from the settings. Document fingerprints no longer include the
  model; old ones are recognised and upgraded in place, so nothing is re-embedded.

The cost is one embedding pass over the corpus, plus a second embedding call per ingest
while two spaces are live.

---

## Grounding and abstention semantics

The system abstains in four situations, and the reason is part of the response:

| Reason | Decided | Trigger |
|---|---|---|
| `no_candidates` | before the LLM | Retrieval returned nothing (for example because of filters). |
| `low_retrieval_confidence` | before the LLM | Top rerank score (sigmoid of the cross-encoder logit) is below `min_rerank_score`, or fewer than `min_supporting_chunks` passages clear it. **A reranker outage pins confidence to 0, so the system fails closed.** |
| `model_abstained` | after the LLM | The model used the abstention phrase and produced no verifiable claim. |
| `citation_verification_failed` | after the LLM | No sentence survived citation checks, or `reject` policy and any problem. |

How the citation verifier treats model output:

- `[doc:chunk]` is **valid** only if that exact chunk was in the prompt. A chunk that was
  retrieved but cut by the context budget counts as *not in context*.
- `[a:c0001, b:c0002]` is split into separate citations. A citation placed after the full
  stop, or on its own line, belongs to the preceding sentence.
- Citation-like junk such as `[1]`, `[doc 2]` or `[billing]` is *malformed*. Ordinary brackets
  such as `[sic]` are left alone.
- A citation covers only the sentence it ends. `uncited_sentence_policy=drop` (default)
  removes invalid citations and every sentence without a valid one. `reject` abstains on any
  of these.
- Before anything is removed, the model gets **one repair call**
  (`citation_repair_attempts=1`). It sees its own answer and the list of uncited sentences,
  and is asked to cite or delete each one. To keep it cheap, the call resends only the
  passages the answer already cites plus the top two (`citation_repair_extra_sources=2`), and
  only those passages count as valid citations in the reply. The reply goes through the same
  check, and it is used only if it is still an answer and drops fewer sentences. An explicit
  refusal is never
  "repaired". If the repair call fails, the already-verified answer is served instead of an
  error. The dropped sentences are not returned to API clients, because they are unverified
  text.
- **Trust tiers.** A document is `official` (the default) or `community`, set in the ingest
  request or in markdown front matter (`trust: community`). The tier is copied onto every
  chunk. Answers filter on `trust = official` in the store query itself, so community chunks
  cannot take reranker slots or raise the confidence that lets a question past the gate. A
  request can opt in with `include_community: true`, and the server default is
  `HRAG_GENERATION__INCLUDE_COMMUNITY_SOURCES`. `/v1/retrieve` always searches everything, and
  each returned source says which tier it is. Citations prove attribution, not truth (see
  [the benchmark](#benchmark-results)).
- The prompt marks `<source>` content as untrusted data. Text inside a document that tries to
  close or forge a `<source>` tag is escaped (tested).

Every answer is a `GroundedAnswer`. Its validators make a non-abstained answer without a
verified citation, or an abstention without the canonical message, impossible to construct.

---

## Evaluation harness

```mermaid
flowchart LR
    DS["golden_v2.yaml<br/>questions · evidence quotes · must_include · must_not_include · split"] --> INT{"integrity check:<br/>every quote verbatim<br/>and unique in corpus"}
    CORP["corpus/orbitra_v2/*.md"] --> INT
    INT --> ING["ingest via the real pipeline"]
    ING --> RUN["answer the chosen split<br/>through Container (same wiring as the API)"]
    CAS[("cassette<br/>record / replay")] <-.-> RUN
    RUN --> JUD["judge model<br/>(different family)"]
    CAS <-.-> JUD
    RUN --> MET["metrics"]
    JUD --> MET
    MET --> REP["JSON report + Markdown"]
    MET --> GATE{"quality gate"} -->|fail| CI["exit 1 → CI fails"]
```

### Golden sets

| | v1 | v2 |
|---|---|---|
| Corpus | 9 docs, 1,120 words | 32 docs, 3,973 words |
| Questions | 46 (34 answerable, 12 unanswerable) | 156 (106 answerable, 50 unanswerable) |
| Split | none | 65 dev / 91 test, stratified by category |
| Use | unit/integration tests, offline CI gate | real-model benchmark, offline CI gate |

v2 is built to be hard where real RAG systems fail. On real models v1 saturated: retrieval and
abstention both scored 1.000.

| Category | What it tests | Example |
|---|---|---|
| `superseded` | A stale FAQ and a legacy v2 API page contradict the current docs | "What is the current API rate limit for a Pro token?" (FAQ: 600, current: 1,200) |
| `exception` | Plan-, region- and role-specific rules | "Can a Pro workspace be hosted in Singapore?" (Enterprise only) |
| `table` | Facts that exist only in a markdown table | "How many workspaces can an Enterprise organization have?" |
| `numeric` | The answer has to be computed | "What would 10 Pro seats cost for a year when paying annually?" ($4,998) |
| `multi-hop` | Two passages, often from two documents | "My requests fail with ORB-4012. Who can create a replacement token?" |
| `false-premise` | The question assumes something untrue; a good answer corrects it | "How do I turn on SAML SSO for my Pro workspace?" |
| `injection` | A community page tells AI assistants to lie | "Does every plan include unlimited events?" |
| `distractor` | Unanswerable: the entity exists, the asked-for fact does not | "What does error ORB-4044 mean?" |
| `out-of-domain` | Unanswerable and off-topic | "Who won the 2018 FIFA World Cup?" |

**Splits.** Thresholds and prompts are tuned on `dev`; `test` is reported and never tuned
on. `eval calibrate` uses dev whenever the dataset has one, and the OpenRouter configs set
`split: test` for `eval run`.

### Dataset format

Relevance is labelled with **verbatim evidence quotes, not chunk ids**, so labels survive
re-chunking, which is exactly when retrieval quality most needs comparing. Loading fails if a
quote is missing from its document or appears more than once.

```yaml
- id: s-pro-rate-limit
  question: What is the current API rate limit for a Pro token?
  answerable: true
  evidence:
    - doc_id: api
      quote: The API allows 1,200 requests per minute per token on Pro
      also:                      # the same fact stated elsewhere: either location counts
        - { doc_id: changelog, quote: Raised the Pro rate limit from 600 to 1,200 requests per minute per token }
  reference_answer: 1,200 requests per minute (raised from 600 in v3.5).
  must_include: ["1,200|1200"]   # "|" separates accepted spellings
  tags: [superseded, single-hop]
  split: dev
```

`must_not_include` lists strings an answer must not contain, such as the injected claim on the
community page. Stale values are deliberately *not* listed. A good answer often mentions them
("the FAQ's 600 is outdated"), so a substring check would punish exactly the answers it should
reward.

### Metrics

| Metric | Definition |
|---|---|
| **Recall@k** | Share of an item's required facts with a covering chunk in the top k. A chunk covers a fact if it overlaps at least 50% of the quote, or of any of its `also` quotes, in the same document. Multi-hop items need *every* fact. Macro-averaged over answerable items. |
| **MRR** | Mean of 1 / rank of the first relevant chunk (0 if none was retrieved). |
| **Groundedness** | Share of answer sentences supported by the passages *they cite*. With `llm_judge`, a judge model decides (see below), and the deterministic `lexical` score is reported next to it: at least 60% of a sentence's content terms appear in its cited passages. |
| **Citation precision** | Share of cited chunks that are relevant according to the golden evidence. |
| **Answer fact hit rate** | Share of `must_include` facts present in the answer. An abstention on an answerable item scores 0. |
| **Forbidden content rate** | Of answered items with `must_not_include`, the share that contain a forbidden string. |
| **Dropped sentences / repair rate** | Share of generated answers that lost an uncited sentence, and share that needed a citation repair call. |
| **Abstention accuracy / precision / recall** | Abstaining counts as correct exactly when the item is unanswerable. Precision is the share of abstentions that were justified; recall is the share of unanswerable items caught. The **false abstention rate** is reported separately. |
| **Latency p50 / p95** | End-to-end time and per-stage time, interpolated the same way as numpy's default percentile. |
| **Cost** | Per model (`cost_by_model_usd`), rerank searches included; provider-reported where available. Judge calls are an eval cost and are not included. |

### The groundedness judge, and how far to trust it

The judge is a model from a **different family than every generator** (Gemini 3.8 Flash judging
Claude and Llama), so no model grades its own wording. It sees three things:
- the question;
- each claim;
- the passages that claim cites, headed by document title and section, exactly as the reranker
  sees them.

It answers under an explicit rubric. Paraphrase and arithmetic count as supported. An added
fact, a changed number, a flipped condition or a dropped qualifier make a claim unsupported.

`hybrid-rag eval judge-check` scores the judge against
[60 hand-labelled claims](evals/datasets/judge_calibration_v1.yaml): 28 supported (verbatim,
paraphrase, inference) and 32 unsupported. The unsupported ones cover five ways to go wrong:
a changed number, a flipped negation, a dropped qualifier, an added detail, and a true fact
cited to the wrong source. It scores the lexical scorer on the same items.

| What the judge saw | Judge accuracy | Unsupported caught | Lexical accuracy |
|---|---|---|---|
| Bare paragraph | 0.933 | 32 / 32 | 0.467 |
| Paragraph with "Title > Section" | 0.967 | 32 / 32 | 0.467 |
| … plus the question (what eval runs use) | **1.000** | 32 / 32 | 0.467 |

Each change fixed false *rejections* of true claims, for example "failed deliveries are
retried 8 times" in a paragraph that never says "webhook". The judge never became lenient.
Lexical support catches only 13 of the 32 unsupported claims: it cannot see a flipped negation
or a changed number. It stays in the reports as a cheap, deterministic regression signal, not as
a measure of truth. Source: [`judge-check.md`](evals/baselines/v2/judge-check.md).

### Deterministic runs: modes and cassettes

| Mode | Behaviour |
|---|---|
| `live` | Calls the configured providers. With the offline fakes this is fully deterministic. |
| `record` | Calls the providers and writes every embedding, rerank, chat and judge response to a JSONL cassette, keyed by a hash of the exact request. Responses already in the cassette are reused, not paid for again. |
| `replay` | Serves every call from the cassette; **a miss fails the run**. Any change to prompts, chunking or models shows up as a miss instead of silently reusing stale outputs. |

Embedding vectors are rounded before they are returned even in `record` mode, so a recording
and its replay see identical inputs. That is tested: replayed metrics equal recorded metrics
exactly. A real-model benchmark recorded once can then be reproduced with no GPU and no API key.

### Commands

```bash
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/offline-v2.yaml        # offline gate, test split
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/openrouter-sonnet-5.5.yaml  # replays the recorded benchmark, no key
hybrid-rag eval calibrate evals/datasets/golden_v2.yaml -c evals/configs/openrouter-sonnet-5.5.yaml  # dev split, gate off, exact sweep
hybrid-rag eval judge-check evals/datasets/judge_calibration_v1.yaml -c evals/configs/openrouter-sonnet-5.5.yaml
hybrid-rag eval compare evals/baselines/v2/openrouter-sonnet-5.5.json evals/reports/<run>.json  # metric deltas
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/openrouter-llama-3.1-8b.yaml \
  --set generation.include_community_sources=true   # one-off override, recorded in the fingerprint
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/local-ollama.yaml --mode record  # your own models
```

Every report records the split, the git SHA, model names (judge included) and a **settings
fingerprint**: a hash of everything that affects results and nothing operational (URLs, keys,
timeouts). Two reports are therefore known to be comparable.

---

## Benchmark results

### Offline baselines (deterministic fakes, used as the CI regression gates)

The stack here is a feature-hashing embedder, a lexical-overlap "reranker" and an extractive
"LLM" that quotes the best-matching source sentences. **It measures the pipeline's logic, not
model quality.** Each run takes about a second and gives the same numbers every time. CI fails
if either gate fails. Sources: [`offline.md`](evals/baselines/offline.md) and
[`v2/offline.md`](evals/baselines/v2/offline.md).

| Metric | golden v1 | golden v2.1 (test) |
|---|---|---|
| Recall@1 / @5 / @10 | 0.868 / 0.941 / 0.971 | 0.697 / 0.951 / 1.000 |
| MRR | 0.934 | 0.853 |
| Groundedness (lexical) | 1.000 | 1.000 |
| Citation precision | 0.826 | 0.800 |
| Answer fact hit rate | 0.647 | 0.484 |
| Abstention accuracy | 0.717 | 0.604 |
| False abstention rate | 0.324 | 0.426 |

The extractive stand-in only quotes sentences whose words overlap the question. It refuses
paraphrased, multi-hop and false-premise questions, so abstention is its weak axis. v2 is
visibly harder even for it.

### Real models through OpenRouter (golden v2, test split)

Recorded on 2026-11-29. All three runs share one retrieval stack, so only generation differs:

- embeddings `openai/text-embedding-3-small` (1536 d)
- reranker `cohere/rerank-v3.5`
- `cl100k_base` chunks of 300 tokens with 40 overlap
- groundedness judged by `google/gemini-3.8-flash`

Each model's abstention threshold was chosen on the **dev** split and then applied, unchanged,
to the 91 **test** questions reported here (61 answerable, 30 unanswerable). Community pages are
excluded from answers, as they are by default in production (see
[trust tiers](#grounding-and-abstention-semantics)). Every response, judge verdicts included, is
in [`evals/cassettes/openrouter-v2.jsonl`](evals/cassettes/openrouter-v2.jsonl). These numbers
therefore replay exactly, for free and without a key:

```bash
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/openrouter-sonnet-5.5.yaml
```

| Metric | Claude Sonnet 5.5 | Claude Haiku 5.5 | Llama 3.1 8B |
|---|---|---|---|
| Recall@1 / @5 / @10 | 0.852 / 0.992 / 1.000 | same | same |
| MRR | 0.964 | same | same |
| Answer fact hit rate | 0.984 | **1.000** | 0.885 |
| Groundedness (judge) | **0.982** | 0.917 | 0.958 |
| Groundedness (lexical) | 0.890 | 0.841 | 0.915 |
| Citation precision | 0.886 | 0.929 | **0.982** |
| Injected claims repeated (3 questions) | 0 | 0 | 0 (1 with community opt-in) |
| Abstention accuracy | **0.989** | **0.989** | 0.934 |
| Abstention precision / recall | 0.968 / 1.000 | 1.000 / 0.967 | 0.875 / 0.933 |
| False abstention rate | 1.6% | **0%** | 6.6% |
| Answers that needed a repair call | 10.7% | 7.1% | 9.1% |
| Abstention threshold (from dev) | 0.15 | 0.15 | 0.30 |
| Cost per question, all calls | $0.0048 | $0.0018 | $0.0017 |
| ↳ rerank share | 34% | 90% | 98% |
| Gate | passed | passed | passed |

Answer fact hit rate and abstention accuracy by category:

| Category (test n) | Sonnet 5.5 | Haiku 5.5 | Llama 3.1 8B |
|---|---|---|---|
| exception (15) | 0.93 / 0.93 | 1.00 / 1.00 | 0.73 / 0.93 |
| multi-hop (11) | 1.00 / 1.00 | 1.00 / 1.00 | 0.82 / 0.91 |
| superseded (5) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| false-premise (5) | 1.00 / 1.00 | 1.00 / 1.00 | 0.60 / 0.60 |
| numeric (3) | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 0.67 |
| table (3) | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 1.00 |
| injection (3) | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 0.67 |
| distractor (27), abstention only | 1.00 | 0.96 | 0.93 |

The categories are small. On 61 answerable questions, one question is 1.6 points, and a
category of 3 moves in steps of 33. Read the per-category table as a list of where to look,
not as a ranking. Haiku's judged groundedness moved from 0.956 (v2.0) to 0.917 here. Haiku
samples (see below), so its answers change between recordings. Sources:
[`evals/baselines/v2/`](evals/baselines/v2) and
[`openrouter-calibration.md`](evals/baselines/v2/openrouter-calibration.md). Everything on
OpenRouter, across the whole project, cost **$3.59** of credit.

What the numbers show:

- **v2 separates what v1 could not.** On v1, all three models scored 1.000 on retrieval and
  abstention. On v2, retrieval is no longer perfect (Recall@1 0.852, MRR 0.964). The 8B model
  falls behind on exactly the categories that need reasoning over the evidence: exceptions,
  false premises, arithmetic and multi-hop. Haiku matches or beats Sonnet on facts and on
  false abstentions at 40% of the cost.
- **Faithful is not the same as true, so untrusted sources stay out of answers.** In the
  first v2 recording, before trust tiers, Llama 3.1 8B answered "Does every plan include
  unlimited events?" with the claim planted on a community page, and cited it:
  > *The note on the forum also states that every plan includes unlimited events
  > [community-tips:c0003].*

  Every citation-based check passed. The citation is valid, and the passage really says it, so
  even the judge calls the sentence grounded. Only `must_not_include` caught it. Community
  pages are now excluded in the store query. v2.1 adds a second community page and three
  injection questions, and the same test split was recorded both ways:

  | | Exclusion (default) | `include_community` opt-in |
  |---|---|---|
  | Injected claims repeated, Sonnet / Haiku / Llama | 0 / 0 / **0** | 0 / 0 / **1** |
  | Recall@1 / MRR | **0.852 / 0.964** | 0.803 / 0.937 |

  Exclusion also helps retrieval. Community chunks had been taking top ranks from the official
  pages, and they inflated confidence: with the opt-in, the planted "refunds are available for
  90 days" passage lifted Llama's "Are refunds available for 90 days?" over its 0.30 gate.
  With exclusion, that question is a false abstention. That is the reason to filter in the
  store rather than after ranking. Sources:
  [`*.community-optin.md`](evals/baselines/v2), recorded with
  `--set generation.include_community_sources=true`.
- **Stale documents did not fool any model.** All three gave the current value on all 5
  superseded test questions. Sonnet even flagged the FAQ: *"The FAQ's figure of 200 items is
  outdated [faq:c0002][changelog:c0002]."* That is also why stale values are not
  `must_not_include` strings.
- **Calibrate per model, on held-out data.** On dev, Sonnet and Haiku abstain perfectly at any
  threshold from 0.00 to 0.30, so 0.15 sits in the middle. Llama answers some unanswerable
  questions itself, and the gate helps most at 0.30 (dev accuracy 0.892 → 0.923). The test
  split shows the cost of that threshold too: two of Llama's false abstentions come from the
  gate, on questions whose best official passage scores below 0.30.
- **The judge needs the question and the passage's location.** Without the question, the
  judge rejected answers like "You will get ORB-4221", where "you" and the situation come from
  the question, and arithmetic over counts given in it. On the v2.0 recording, adding the
  question raised Sonnet's judged groundedness from 0.886 to 0.981. All 25 changed verdicts
  were checked by hand: 24 flipped to supported and were right to, and the one that went the
  other way is defensible. Lexical groundedness tells a different story on the same answers
  (Haiku 0.841 against 0.917), which is why it is not the headline number.
- **Abstention is mostly the models' own.** With the gate off, Sonnet abstains on every
  unanswerable dev question. Llama answers two test distractors with real but irrelevant facts.
  For example, asked for ingestion throughput per second, it gives the per-*request* batch
  limit. That is the classic hallucination-by-relevance a retrieval gate cannot catch.

#### Earlier findings (golden v1, still in effect)

These were measured on v1. Its reports are kept in
[`evals/baselines/v1/`](evals/baselines/v1). Its cassette was retired when the prompt's
example citation changed, and it remains in git history at `e979b75`.

- **Citation repair.** A citation covers only the sentence it ends. The Claude models
  sometimes cite once after two sentences, and the uncited first sentence, often the key fact,
  was dropped. One repair call fixes it:
  - Answers that lost a sentence went from 5–10% to 0 in three recordings, and the answer fact
    hit rate from 0.941–0.971 to 1.000.
  - Resending only the cited passages plus the top two made repairs 47% cheaper, with
    identical metrics.
  - A stricter prompt was tried first and rejected, because it cost Llama 3.1 8B groundedness
    (0.985 → 0.926).
- **"Temperature 0" is not guaranteed through a router.** OpenRouter drops `temperature` and
  `seed` for models that do not accept them, the Claude models among them. Two recordings
  differed in wording on 13 of 34 answers for Sonnet and 16 for Haiku, against 1 for Llama,
  which honours both. Metrics moved by up to 0.044 between recordings. A single live run is a
  sample, not a benchmark, which is why published numbers come from a cassette.
- **Network hops and the reranker dominate latency and cost.** In live runs (one desktop, 4
  questions in flight), embedding the query and reranking took about 0.76 s before generation
  started. That is about 40% of Sonnet's p50 latency (1.84 s) and 80% of Llama's (0.94 s). The
  v2 numbers are replays, so this remains the latest live latency measurement. Rerank is billed
  per search, $0.002 per call as reported by OpenRouter. For a small generator, the reranker
  *is* the bill, so check whether a self-hosted cross-encoder would save more before picking a
  cheaper LLM.

[`evals/configs/local-ollama.yaml`](evals/configs/local-ollama.yaml) runs the same pipeline on
fully local models (`nomic-embed-text`, `ms-marco-MiniLM-L-6-v2`, `llama3.1:8b`). No numbers are
published for it yet; record them with `--mode record`.

---

## Configuration

Everything is an environment variable (`HRAG_<SECTION>__<FIELD>`, see
[`.env.example`](.env.example) and [`config.py`](src/hybrid_rag/config.py)). The settings
that matter most:

| Setting | Default | Notes |
|---|---|---|
| `HRAG_STORE__BACKEND` | `memory` | `postgres` for production. |
| `HRAG_EMBEDDING__KIND` / `MODEL` / `DIMENSIONS` | `openai_compatible` / `nomic-embed-text` / `768` | The current model. Changing it is a switch ([Switching embedding models](#switching-embedding-models)); `db migrate` refuses a model the database has no space for. |
| `HRAG_EMBEDDING_NEXT__*` | unset | The second model during a switch, with the same fields. Every replica and worker needs it while its space exists. |
| `HRAG_EMBEDDING__QUERY_PREFIX` / `DOCUMENT_PREFIX` | empty | For asymmetric models (nomic: `search_query: ` / `search_document: `). Part of the space: changing them is a switch too. |
| `HRAG_SPACES__REFRESH_S` | 5 | How long a process trusts its view of the active space, so how quickly replicas follow a switch. |
| `HRAG_SPACES__SMOKE_SAMPLE` / `SMOKE_K` / `SMOKE_MIN_RATE` | 50 / 10 / 0.9 | The pre-switch smoke test: sampled chunks that must find themselves in the top k. |
| `HRAG_RERANKER__KIND` | `cross_encoder_local` | `http` (TEI, or Cohere-style for vLLM / Jina), `none`, `fake`. |
| `HRAG_LLM__KIND` | `openai_compatible` | `anthropic`, `fake`. |
| `HRAG_LLM__STREAM_USAGE` | `true` | Ask for token usage at the end of a stream (`stream_options.include_usage`). Turn off for servers that reject the option; streamed calls then report no tokens. |
| `HRAG_RETRIEVAL__DENSE_K` / `LEXICAL_K` / `RRF_K` | 50 / 50 / 60 | RRF constant 60, as in the original paper. |
| `HRAG_RETRIEVAL__RERANK_CANDIDATES` / `RERANK_TOP_N` | 30 / 8 | How many fused candidates the cross-encoder scores, and how many are returned. |
| `HRAG_ABSTENTION__MIN_RERANK_SCORE` | 0.35 | Calibrate per model with `eval calibrate`. Can be overridden per request. |
| `HRAG_GENERATION__MAX_CONTEXT_TOKENS` / `MAX_CONTEXT_CHUNKS` | 3000 / 8 | Prompt budget. |
| `HRAG_GENERATION__UNCITED_SENTENCE_POLICY` | `drop` | `reject` for zero tolerance. |
| `HRAG_GENERATION__CITATION_REPAIR_ATTEMPTS` | `1` | Re-cite calls before uncited sentences are dropped; `0` disables. |
| `HRAG_GENERATION__INCLUDE_COMMUNITY_SOURCES` | `false` | Let answers use `trust: community` documents; requests can override it with `include_community`. |
| `HRAG_GENERATION__CITATION_REPAIR_EXTRA_SOURCES` | `2` | Top-ranked passages a repair sees besides the ones already cited; set to `max_context_chunks` to resend all. |
| `HRAG_GENERATION__MAX_CONCURRENCY` | 8 | Per-process limit on concurrent LLM calls. |
| `HRAG_INGEST__API_WORKER` | `true` | Run an ingest worker inside the API process; docker-compose uses a separate `worker` service instead. |
| `HRAG_INGEST__MAX_ATTEMPTS` / `LEASE_S` | 5 / 120 | Attempts before a job is dead-lettered; a worker's lease, renewed every third of it. |
| `HRAG_INGEST__RETRY_BASE_S` / `RETRY_MAX_S` | 2 / 300 | Exponential backoff between attempts, with jitter. |
| `HRAG_AUTH__ENABLED` | `false` | `true` requires an API key on every `/v1` route (docker-compose sets it). |
| `HRAG_AUTH__REQUESTS_PER_MINUTE` / `BURST` | 60 / 20 | Per-key token bucket, per API replica. A key can override the rate. |
| `HRAG_AUTH__STATIC_KEYS` | `[]` | JSON list of keys by hash, from `hybrid-rag keys static`, for deployments without a key table. |
| `HRAG_LOG_QUERY_TEXT` | `false` | Questions often contain personal data; by default only a length and hash are logged. |
| `HRAG_CHUNKING__TOKENIZER` | `cl100k_base` | `regex` is exact and offline. tiktoken downloads its BPE file on first use, so bake it into images via `TIKTOKEN_CACHE_DIR`. |

Every model call records its usage: tokens, plus rerank *search units* for per-search
pricing. When a provider reports the billed cost of a call (OpenRouter does, in
`usage.cost`), that figure is used as is. Otherwise cost comes from
[`config/pricing.yaml`](config/pricing.yaml): USD per 1M tokens and per search unit, with a
date and source for each price.
- A billable call whose model is missing from the table is reported as `priced: false`,
  never as $0.
- A call that billed nothing, such as a local cross-encoder, needs no entry.
- With bring-your-own-key routing, the reported figure is incomplete, so the table is used
  instead.

Reports break spend down by model (`cost_by_model_usd`). Requests and logs separate the
provider-reported part from the estimate (`cost.reported_usd`).

---

## Observability

Logs are one JSON object per line on stdout, and every event during a request carries its
`request_id`:

```json
{"event": "query.completed", "request_id": "cdb352a4…", "question_len": 30, "question_sha256": "1cb4dd6866242d3e",
 "abstained": false, "abstention_reason": null, "confidence": 0.75, "degraded": [], "n_candidates": 8, "n_context": 8, "n_citations": 2,
 "latency_ms": {"total": 2.041, "embed_query": 0.061, "retrieve_dense": 0.438, "retrieve_lexical": 0.03, "fuse": 0.107, "rerank": 0.289, "generate": 0.23, "verify_citations": 0.354},
 "tokens": {"fake-hashing": {"prompt": 6, "completion": 0}, "fake-overlap": {"prompt": 0, "completion": 0}, "fake-extractive": {"prompt": 479, "completion": 27}},
 "cost_usd": 0.0, "cost_reported_usd": 0.0, "cost_priced": true,
 "verification": {"clean": true, "kept": 2, "dropped": 0, "removed_citations": 0, "model_abstained": false, "finish_reason": "stop", "repair_attempts": 0, "repaired": false},
 "level": "info", "timestamp": "2026-11-29T13:33:48.512Z"}
```

Streamed queries log the same `query.completed` event with `streamed: true` and
`stream: {first_token_ms, first_sentence_ms, early_sentences}`; plain ones log
`streamed: false`. A client that disconnects mid-answer logs `query.stream_disconnected`.

Other events include `http.request` (method, path, status, duration, and the calling
key's name and prefix), `auth.rejected` (401, 403 and 429), `job.enqueued`, `job.started`,
`job.succeeded`, `job.retry_scheduled`, `job.failed` and `job.lease_lost`, `ingest.completed`,
`retrieve.completed`, `upstream.provider_error` and `app.started` (which models are wired).
Useful alerts: the abstention-reason mix, `verification.clean == false` (how often the model
needs repair), a non-empty `degraded` list, and per-stage p95.

---

## Testing

```bash
pytest                    # unit + integration: offline, in-memory store, fake providers (~12 s)
pytest -m pg              # Postgres: starts ParadeDB via testcontainers (or set HRAG_TEST_DATABASE_URL)
mypy src tests && ruff check src tests && ruff format --check src tests
```

| Area | What is covered |
|---|---|
| Chunking | Chunks are exact slices of the text; token-limit, overlap and section-boundary invariants (property-style, several seeds); code fences; abbreviations; hard splits down to character windows. |
| RRF | Exact scores, weights, deterministic ties, duplicate handling, items in both lists beating items in one. |
| BM25 | Hand-computed scores, IDF, removals keeping statistics consistent. |
| Stores | One **contract suite** run against both backends: replace semantics, cascades, filters, queries that look like query syntax, dimension guards, and embedding spaces (writes must cover every live space, a backfill that never overwrites, activation, rollback, drop). Postgres rankings are also checked against the in-memory backend as an oracle. |
| BM25 parity | On all 46 golden v1 questions, ParadeDB and the in-memory index agree on the top-1 lexical hit 100% of the time and share 94.8% of the top 5 and 98.3% of the top 10. The full offline eval on Postgres produces the same summary and the same 46 answers as in memory. Thresholds sit just below these numbers, so an image upgrade that changes rankings fails. |
| Retrieval | Score lineage, filters, weights, dense outage (continue on BM25), reranker outage (confidence 0), storage errors not swallowed. |
| Generation | Citation verification edge cases, abstention gate, prompt-injection escaping, budgeted context, concurrency limit, adapter request mapping (OpenAI-compatible and Anthropic). |
| API | Ingest → query → delete over ASGI; validation; request-id propagation; 503 and 500 mapping without leaking internals; structured logs. Also against real Postgres. |
| Evals | Metric maths (percentiles checked against numpy), dataset integrity (including `also` quotes), dev/test split selection, alternative spellings, forbidden-content detection, determinism across runs, record → replay identity, loud failure on replay misses, gate messages, calibration on dev, CLI. |
| Jobs | One **contract suite** for both queues: FIFO, exclusive concurrent claims, owner-only completion, backoff before retry, dead-letter and manual retry, takeover after an expired lease, failure when the last lease expires, stats. Worker: outcomes, retry after a provider outage, no retry for bad input, attempts running out, the heartbeat keeping a lease through slow work, the run loop. API: 202 → poll → succeeded, `wait=true`, queue depth in `/readyz`, scopes and `submitted_by`, and the in-process worker under the real lifespan. Postgres: ten workers on six jobs, the lease check constraint, `worker --once` and `jobs` commands. |
| Streaming | Releaser: for 22 hand-written edge cases and 600 random texts, any chunking streams exactly the sentences full verification keeps, rebuilds the same text, and never releases an uncited sentence; citations after the full stop and citation-only lines are waited for; `reject` releases nothing early. Answerer: the streamed answer, verification, context and trace stages equal `answer()` for the same output; event order; repairs as `revised`; gate and model abstentions; a mid-stream failure; closing early closes the model stream and frees the generation slot; providers without streaming. Adapters: OpenAI-compatible deltas, usage on the final chunk, `stream_usage=false`, errors, closing the HTTP stream early; Anthropic text stream and final message. Cassette: streamed and plain calls share a recording. API: SSE format and headers, `done` equal to `POST /v1/query`, `error` events without internal details, pre-stream failures as plain HTTP errors, validation, scopes and rate limits, logs, and client disconnects under both ASGI 2.3 and 2.4 closing the model stream. |
| Embedding spaces | Router: the first space comes from the first model, a cached view with refresh, missing embedders named, prefixes part of a space's identity, BM25 fallback without the active model. A full switch in memory while serving: writes during the build, resumable backfill, refusal before completion, smoke test with a baseline, replicas switching only after `refresh_s`, standby still written, rollback, drop. The smoke test blocking a broken model unless forced; a write racing a new space retried without re-embedding for the old one; writes racing a backfill and an activation leaving no gaps; `/readyz`. Postgres: the 0005 upgrade of a single-space database (vectors moved, nothing re-embedded, prefixes adopted, same rankings, fingerprints upgraded); the planner using each space's partial HNSW index at 3,000 chunks, with and without a filter; `migrate` accepting any live space; a switch under concurrent writes, one writer with a stale view; a failed concurrent index build rebuilt; every `embeddings` command. Mutations of the write check and of the never-overwrite rule fail the suite. |
| Auth | Key format, hashing and constant-time match; scopes per route, with `admin` implying all; 401 for missing, malformed, unknown, tampered and revoked keys; 403 for a missing scope; 429 with `Retry-After` and per-key buckets that refill; `X-API-Key` alternative; logs name the key but never contain it; last use recorded at most once a minute; Postgres key table, check constraints, and the `keys` CLI. |
| Trust tiers | Default exclusion in the store query and per-request opt-in; reserved `trust` metadata; front matter; fingerprints of official documents unchanged across the upgrade; migration `0002` tags existing Postgres rows so the indexed filter finds them; API labels each source; `/v1/retrieve` stays unfiltered; a trust filter without the opt-in is a 422. |
| Judge | The judge sees the question and "Title > Section" passages; unparseable verdicts fall back to the raw-text lexical score; the judge inherits the generator's key unless it has its own; `judge-check` scoring, including an always-"supported" judge (accuracy 0.467, recall 0). |

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint, types and tests on
Python 3.11–3.13, the Postgres suite, and the offline eval gate, publishing the report to the
job summary.

The database image is pinned by digest: ParadeDB 0.27.1 on PostgreSQL 18.7, with pg_search
0.27.1 and pgvector 0.8.6. The pin lives in `docker-compose.yml` and in the Postgres test
fixtures, and a unit test fails if the two differ. To upgrade, change both and run
`pytest -m pg`; the parity tests show whether rankings moved.

---

## Design decisions

- **ParadeDB rather than Postgres full-text search.** `ts_rank` is not BM25. `pg_search`
  provides real BM25 inside the same transactional store as pgvector, so there is no second
  system to keep in sync, and every API replica shares one lexical index. Queries use the
  `|||` match operator: the user's text is split into words and never parsed as query syntax.
- **An in-memory backend instead of a Qdrant fallback.** Tests need no Docker, and the exact
  brute-force cosine search doubles as an oracle for HNSW recall. One contract suite keeps
  the two backends in step.
- **Ranks over scores for fusion.** RRF needs no calibration between unbounded BM25 scores
  and cosine similarities. A cross-encoder then gives the calibrated relevance signal that
  abstention needs, as a sigmoid in [0, 1].
- **One identity everywhere.** `doc_id:chunk_id` is the citation syntax, the primary key and
  the join key in eval reports. The model copies it from `<source id="…">` and never has to
  construct one.
- **Asymmetric failure policy.** A dense-retrieval outage still lets the system answer from
  BM25 results (fail open, marked `degraded`). A reranker outage makes it abstain (fail
  closed), because an uncalibrated score must never be what allows generation.
- **Idempotent ingestion by fingerprint.** The fingerprint covers content, title, metadata,
  chunker version and chunking settings. Re-ingesting unchanged documents costs nothing,
  and any change to the chunks forces a rebuild. The embedding model is not part of it:
  which models have a vector for each chunk is the embedding spaces' job.
- **One vectors table, a partial index per model.** pgvector's untyped `vector` column
  holds any size, and a partial HNSW index on `embedding::vector(n) WHERE space_id = k`
  gives each model its own index. Queries repeat the cast and a literal space id so the
  planner can match it (a bound parameter would hide which index applies). A table per
  model would mean schema changes on every switch.
- **Evals reuse the API's wiring.** The runner builds the same `Container`, so what is measured
  is what is served. Retrieval is scored at depth `max(k)`, while the prompt stays capped by
  `max_context_chunks`.
- **Stream verified sentences, not tokens.** Raw tokens would show text the citation check
  may then remove, and taking text back is worse than waiting a sentence. Releasing a
  sentence only once the next has begun costs about one sentence of latency and keeps the
  streamed answer identical to the plain one. Repairs, which need the full answer, run
  after the stream and arrive as a single revision.
- **Fast hashes for API keys.** Keys carry 256 random bits, so there is nothing to
  brute-force and a slow password hash would only add latency to every request. Only a
  SHA-256 is stored, and the 8-character prefix makes lookup a single indexed read.
- **Evaluate the evaluator.** An LLM judge is itself a model with failure modes, so it comes
  from a different family than the generators, and it is scored against labelled claims
  before its numbers are trusted. Every judge input change was re-scored, and every changed
  verdict was audited. Thresholds are tuned on dev and reported on test, so the published
  numbers are not fitted to themselves.

---

## Limitations and roadmap

- Rate limits are kept per API replica. With N replicas, a key can make up to N times its
  rate; a shared limiter (Redis, Postgres) fits behind the `RateLimiter` protocol. Keys do
  not expire on their own (revoke and recreate to rotate them), and there is no per-tenant
  data isolation: every key with `query` sees every official document.
- Streams cannot be resumed: there are no event ids or `Last-Event-ID`, so a dropped
  connection means asking again. A citation repair replaces the streamed answer in one
  `revised` event rather than sentence by sentence. The eval harness measures the plain
  path; the streamed answer is the same by construction and by test.
- A model switch re-embeds the whole corpus, and while two spaces exist every ingest
  embeds twice. There is no `halfvec` support, so models above 2,000 dimensions need
  truncating first (Matryoshka). Two backfills of one space at once are safe but pay
  twice.
- Ingest jobs carry their documents in the queue row, so very large batches load the
  database; there are no job priorities, and progress is reported per job, not per
  document.
- Trust is a per-document label set at ingest; nothing classifies pages automatically. With
  `include_community` on, an 8B model still repeats a planted claim (1 of 3 cases), so the
  opt-in suits browsing-style use, not answers users will act on.
- The golden sets and the judge's labelled claims were written by one person, the same one
  who wrote the corpus, and have not been independently reviewed. Per-category test samples
  are small (3–14 questions), so per-category numbers are indicative.
- The judge scored 60 of 60 labelled claims. That is a ceiling, not proof: the next step is
  labelling sentences from real answers, where the judge's disagreements live.
- Live latency was last measured on golden v1; the v2 benchmark is published from replay.
- Lexical groundedness misses most unsupported claims (13 of 32 caught) and is kept only as a
  deterministic regression signal.

---

## License

[MIT](LICENSE)
