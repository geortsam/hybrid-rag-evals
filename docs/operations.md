# Operations

Deploying and running the service: the containers, configuration, ingestion jobs, switching
embedding models, logs, and the security model. The HTTP interface is in the [API
reference](api.md).

## Deployment

`docker compose up -d` runs the whole stack. Each service has one job:

| Service | Runs | Notes |
|---|---|---|
| `db` | ParadeDB (Postgres with pgvector and pg_search) | Pinned by digest, see below. Health-checked with `pg_isready`. `shm_size: 2gb`: parallel index builds need about 1 GB of shared memory, and Docker's 64 MB default fails them. |
| `migrate` | `hybrid-rag db migrate`, then exits | `api` and `worker` start only after it succeeds. |
| `api` | `uvicorn hybrid_rag.api.app:create_app --factory` | API keys required. Scale it horizontally; replicas share nothing but the database. One process takes about 96 requests/s with tuned settings ([performance](performance.md)). Past 400 concurrent connections it answers 503 at once (`--limit-concurrency`) instead of queueing. |
| `worker` | `hybrid-rag worker` | Drains the ingest queue. `docker compose up -d --scale worker=3` adds more. |
| `ollama` | Ollama, with `--profile local-llm` | Optional, for fully local models. |

- **Probes.** `/healthz` is liveness (the process serves). `/readyz` is readiness: the store
  answers and this replica can embed queries for the active embedding space. Point the load
  balancer at `/readyz`, so a replica without the right embedding model is taken out of
  rotation instead of answering from BM25 alone.
- **What replicas keep in memory.** Rate-limit buckets (so limits are per replica) and their
  view of the active embedding space (refreshed every `HRAG_SPACES__REFRESH_S`). Nothing else:
  any replica can serve any request, and any worker can take any job.
- **Migrations** are forward-only, checksummed (editing an applied one is an error) and run
  under an advisory lock, so every replica may run `db migrate` at startup. Run them before
  the new code starts. Some are not backward compatible: 0005 moves vectors out of
  `chunks.embedding`, so replicas of an older release fail queries until they are
  replaced. Roll such an upgrade out as one step.

### Public demo on Vercel

[`vercel_app.py`](../vercel_app.py) runs the API as a Vercel Function, for a public demo rather
than production:
- It uses the in-memory store. Each function instance ingests the Orbitra v2 corpus at
  startup, with the passages' vectors made ahead of time
  ([`evals/vectors/`](../evals/vectors), `HRAG_EMBEDDING__VECTOR_FILE`), so a cold start
  makes no embedding calls. Before, a cold start spent about 7 of its 14 s on 30-odd
  embedding calls made one after another.
- It answers with the Haiku setup from the benchmark, through OpenRouter.
- Anyone may ask, 10 questions a minute per visitor (`HRAG_AUTH__PUBLIC_QUERY`).
- No API key is configured, so nobody can ingest or delete documents.

The project's settings: framework FastAPI, root directory the repository root, and one
environment variable, `OPENROUTER_API_KEY`. Use a key of its own with a credit limit set on
OpenRouter: that limit is the real cap on spending. Any `HRAG_*` variable set in the project
overrides the entrypoint's defaults. `.vercelignore` keeps tests, docs and the other corpora
out of the function.

The app counts requests per function instance, so on its own the limit grows with the number
of instances. A firewall rule holds it across them. It lives in the Vercel project, not in
this repository, so a new project needs its own (Firewall → Rules → Add Rule, then Publish;
the Hobby plan allows one rate limit rule):

| Field | Value |
|---|---|
| If | Request Path is any of `/v1/query`, `/v1/query/stream`, `/v1/retrieve` |
| And | Method equals `POST` |
| Rate limit | Fixed window, 60 seconds, 10 requests, key: IP Address |
| Then | Too Many Requests (429) |

The three paths share one count. Vercel answers the 11th request itself, without running the
function, and its 429 has no `Retry-After`. It counts per region, so a caller spread over
several regions gets the limit in each. Keep the number in step with
`HRAG_AUTH__PUBLIC_REQUESTS_PER_MINUTE`, and note that the rule also applies to requests with
an API key, if you configure any.

After changing the corpus, the chunking or the embedding model, rebuild the vectors with
`python vercel_app.py` (it reads the OpenRouter key from `.env`; vectors already in the file
are reused, so only new passages are paid for) and commit the file. A stale file still
works, since passages missing from it are embedded live, but the slow cold start comes back,
so a CI check (`pytest -m network`) fails until it is rebuilt.

### Database image

The database image is pinned by digest: ParadeDB 0.27.1 on PostgreSQL 18.7, with pg_search
0.27.1 and pgvector 0.8.6. The pin lives in `docker-compose.yml` and in the Postgres test
fixtures, and a unit test fails if the two differ. To upgrade, change both and run
`pytest -m pg`; the parity tests show whether rankings moved.

## Configuration

Everything is an environment variable (`HRAG_<SECTION>__<FIELD>`, see
[`.env.example`](../.env.example) and [`config.py`](../src/hybrid_rag/config.py)). The settings
that matter most:

| Setting | Default | Notes |
|---|---|---|
| `HRAG_STORE__BACKEND` | `memory` | `postgres` for production. |
| `HRAG_DATABASE__POOL_MAX_SIZE` | 10 | Connections per process; at least peak requests/s × 0.1. A pool of 10 capped one process at about 70 rps in the [load test](performance.md). |
| `HRAG_DATABASE__PARALLEL_WORKERS_PER_QUERY` | 0 | `max_parallel_workers_per_gather` for this service's connections. 0 keeps each search in one process, which under load used about a third of the database CPU. Empty keeps the server's setting. |
| `HRAG_EMBEDDING__KIND` / `MODEL` / `DIMENSIONS` | `openai_compatible` / `nomic-embed-text` / `768` | The current model. Changing it is a switch ([Switching embedding models](#switching-embedding-models)); `db migrate` refuses a model the database has no space for. Up to 4,000 dimensions; above 2,000 the index uses half precision ([models above 2,000 dimensions](#models-above-2000-dimensions)). |
| `HRAG_EMBEDDING__VECTOR_FILE` | unset | Passage vectors made ahead of time by `hybrid-rag vectors build PATHS --out FILE`, for a process that ingests a fixed corpus at startup (the in-memory demo). Passages found there are not embedded again; a file made with another model, size or document prefix is ignored with a warning. Queries are always embedded live. |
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
| `HRAG_GENERATION__DECOMPOSE_QUESTIONS` | `false` | Split a question that needs several facts into separate searches, searched and reranked concurrently. Adds one small model call before retrieval on every question (Haiku: p50 0.74 s) and about 40% to the cost of a hosted reranker. Turn on when users ask questions that combine facts from different documents ([measured effect](evaluation.md#question-splitting)). |
| `HRAG_GENERATION__HISTORY_TURNS` | 4 | Earlier turns of a conversation used to rewrite a follow-up question, the most recent ones ([follow-up questions](api.md#follow-up-questions)). |
| `HRAG_GENERATION__MAX_QUESTION_PARTS` / `DECOMPOSE_KEEP_WHOLE` | 3 / `true` | The most parts a question is split into; whether the whole question is still searched, leading the merge, so a bad split cannot push out what it finds. |
| `HRAG_GENERATION__MAX_CONCURRENCY` | 8 | Per-process limit on concurrent LLM calls. 8 protects a local GPU server and caps a process at about 10 requests/s; for hosted models use peak rps × p95 generation time, e.g. 128. |
| `HRAG_FAKE_LATENCY__EMBED_MS` / `RERANK_MS` / `GENERATE_MS` | unset | Load tests only: (median, p95) delays for the fake providers, e.g. `[392,449]`. Refused with real providers. |
| `HRAG_INGEST__API_WORKER` | `true` | Run an ingest worker inside the API process; docker-compose uses a separate `worker` service instead. |
| `HRAG_INGEST__MAX_ATTEMPTS` / `LEASE_S` | 5 / 120 | Attempts before a job is dead-lettered; a worker's lease, renewed every third of it. |
| `HRAG_INGEST__RETRY_BASE_S` / `RETRY_MAX_S` | 2 / 300 | Exponential backoff between attempts, with jitter. |
| `HRAG_AUTH__ENABLED` | `false` | `true` requires an API key on every `/v1` route (docker-compose sets it). |
| `HRAG_AUTH__REQUESTS_PER_MINUTE` / `BURST` | 60 / 20 | Per-key token bucket, per API replica. A key can override the rate. |
| `HRAG_AUTH__PUBLIC_QUERY` / `PUBLIC_REQUESTS_PER_MINUTE` | `false` / 10 | With auth on, callers without a key may use the query routes, limited per client address. Ingest and delete still need a key. |
| `HRAG_AUTH__CLIENT_IP_HEADER` | unset | The header a trusted proxy puts the caller's address in (Vercel: `x-real-ip`). Unset: the connection's address. Only set it behind a proxy that overwrites the header. |
| `HRAG_AUTH__STATIC_KEYS` | `[]` | JSON list of keys by hash, from `hybrid-rag keys static`, for deployments without a key table. An entry's `tenant` defaults to `default` ([tenants](api.md#authentication-and-rate-limits)). |
| `HRAG_UI__ENABLED` | `true` | Serve [the web page](api.md#the-web-page) at `/` and its files under `/ui`. `false` leaves the API only. |
| `HRAG_UI__TITLE` / `EXAMPLE_QUESTIONS` | `Hybrid RAG` / `[]` | The page's name, and up to 8 questions offered on the empty page, as a JSON list. |
| `HRAG_LOG_QUERY_TEXT` | `false` | Questions often contain personal data; by default only a length and hash are logged. |
| `HRAG_CHUNKING__TOKENIZER` | `cl100k_base` | `regex` is exact and offline. tiktoken downloads its BPE file on first use, so bake it into images via `TIKTOKEN_CACHE_DIR`. |

Every model call records its usage: tokens, plus rerank *search units* for per-search
pricing. When a provider reports the billed cost of a call (OpenRouter does, in
`usage.cost`), that figure is used as is. Otherwise cost comes from
[`config/pricing.yaml`](../config/pricing.yaml): USD per 1M tokens and per search unit, with a
date and source for each price.
- A billable call whose model is missing from the table is reported as `priced: false`,
  never as $0.
- A call that billed nothing, such as a local cross-encoder, needs no entry.
- With bring-your-own-key routing, the reported figure is incomplete, so the table is used
  instead.

Reports break spend down by model (`cost_by_model_usd`). Requests and logs separate the
provider-reported part from the estimate (`cost.reported_usd`).

## Ingestion jobs

`POST /v1/ingest` puts the batch on a durable queue and returns **202** with a job:

```bash
curl -s localhost:8000/v1/ingest -H "Authorization: Bearer $HRAG_KEY" \
  -H 'content-type: application/json' -d @docs.json            # {"job_id": "...", "status": "queued", "status_url": "/v1/jobs/..."}
curl -s localhost:8000/v1/jobs/$JOB -H "Authorization: Bearer $HRAG_KEY"   # queued → running (progress per document) → succeeded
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
- **Urgent batches go first.** A request's `priority` (−10 to 10, default 0) orders the
  queue: workers take the highest priority, then the oldest job. There is no aging, so a
  steady stream of high-priority jobs can hold low-priority ones back indefinitely.
- **Progress is per document.** While a job runs, `GET /v1/jobs/{id}` reports
  `progress: {done, total}` and, in `result`, the outcome of each document finished so far.
  A retried job starts its count again; documents finished before the retry are skipped as
  unchanged.
- **Jobs belong to a tenant.** A job ingests into its key's tenant, and only keys of that
  tenant can see it.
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

## Switching embedding models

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

### Models above 2,000 dimensions

pgvector's HNSW index holds up to 2,000 dimensions of full precision. A space above that,
such as `text-embedding-3-large` at 3,072, is indexed on `embedding::halfvec(n)` instead:
16-bit floats, up to 4,000 dimensions, at half the index size. Only the candidate search
runs at half precision; the scores returned and fused are computed from the stored full
vectors, so they match the in-memory store to 1e-6 (tested at 3,072). Nothing changes in
the switch procedure; `embeddings create` picks the index type from the size. Above 4,000
dimensions, shorten the vectors first (Matryoshka models allow it).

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

## Security model

**Documents are untrusted input.**
- The prompt wraps every passage in `<source>` tags and tells the model their content is data,
  not instructions. Text inside a document that tries to close or forge a tag is escaped
  (tested).
- Documents ingested as `community` stay out of answers unless a request opts in, and the
  filter runs in the store query, so they cannot even influence ranking or the confidence
  gate. The benchmark shows why: an 8B model repeated a claim planted on a community page,
  with a valid citation ([evaluation](evaluation.md#benchmark-results)).
- A verified citation proves attribution, not truth. The evals track planted claims with
  `must_not_include` for exactly that reason.

**Callers are authenticated, scoped and limited.**
- API keys carry 256 random bits. Only a SHA-256 is stored, keys are compared in constant
  time, and logs show only a key's name and 8-character public prefix. Revocation takes
  effect on the next request. See [API keys and rate limits](api.md#authentication-and-rate-limits).
- With `HRAG_AUTH__PUBLIC_QUERY`, callers without a key get the `query` scope only, rate
  limited per client address; limit buckets for addresses are dropped once they refill, so
  their number stays bounded.
- Each key belongs to a tenant and sees only that tenant's documents and jobs; the filter is
  in every store query, and database constraints tie each row's id to its tenant.
- Each key has scopes (`query`, `ingest`, `admin`) and a token-bucket rate limit. Generation
  is capped per process (`HRAG_GENERATION__MAX_CONCURRENCY`), so a burst cannot exhaust a
  local GPU server.
- Overload is shed, not queued: past `--limit-concurrency` connections, uvicorn answers 503
  at once. `hybrid-rag serve` defaults to 200 on Windows, where too many sockets would crash
  the event loop; docker-compose sets 400.
- Inputs are bounded where the schema can: questions up to 4,000 characters, 256 documents
  per ingest request, titles up to 512 characters.

**Data stays where it belongs.**
- Questions are not logged by default, only their length and a hash prefix
  (`HRAG_LOG_QUERY_TEXT` turns logging on).
- Errors return a stable code and the request id. Upstream URLs, SQL and stack traces go to
  the logs only (tested).
- Provider keys are read from the environment as secrets and never logged; `.env` is
  gitignored.
- The web page keeps an API key for the browser tab unless the user asks to remember it,
  sends it only to its own server, and runs under a Content-Security-Policy that allows no
  inline or third-party code ([the web page](api.md#the-web-page)).

**Not covered here; deploy or build these:**
- TLS: terminate it at the proxy or ingress.
- A request body size limit: document text has no maximum, so set one at the proxy.
- Key expiry (rotate by revoking and recreating) and an audit log beyond the structured logs.
- Dependency and image scanning: not part of CI.
