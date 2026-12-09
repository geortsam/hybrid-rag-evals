# Design

How a query flows through the system, where the code lives, the decisions behind it, and how
it is tested. The component diagram is on the [front page](../README.md#architecture).

## What happens to a query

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
    opt decompose_questions on
        A->>L: list the separate searches this question needs
        L-->>A: parts (a single part means search it whole)
        Note over A,R: the question and each part go through the steps below,<br/>concurrently, and the rankings are merged
    end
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

## Repository layout

```
src/hybrid_rag/
├── domain/models.py         frozen Pydantic schemas: Chunk, ScoredChunk, GroundedAnswer, QueryTrace …
├── config.py                typed settings, every field an env var: HRAG_<SECTION>__<FIELD>
├── factory.py               composition root: settings → concrete adapters
├── ingestion/               normalisation, tokenizers, structure-aware chunking, idempotent pipeline
├── storage/                 ChunkStore protocol · in-memory BM25/cosine · Postgres · migration runner
├── spaces/                  embedding spaces: which model serves queries · switch (backfill, smoke test, activate)
├── retrieval/               RRF (pure function) · HybridRetriever with fail-open/fail-closed policy · question splitting · follow-up rewriting
├── generation/              prompt assembly · abstention gate · citation verifier · sentence releaser · answerer · fake LLMs
├── providers/               embedding / rerank / chat (and streaming) protocols + OpenAI-compat, Anthropic, cross-encoder · vector files
├── observability/           structlog JSON logging · per-stage timing · provider-reported or table cost
├── api/                     app factory · DI container · middleware · auth · error mapping · routes
├── ui/                      the web page: HTML template · CSS · JavaScript, served by the API at /
├── auth/                    API keys (hashed) · key stores · per-key token-bucket limiter
├── bench/                   load testing: open-loop generator with a budget guard · synthetic corpus seeder
├── jobs/                    ingest job queue (memory · Postgres SKIP LOCKED) · worker with leases and retries
└── evals/                   dataset integrity · metrics · groundedness · cassettes · runner · reports
evals/
├── corpus/orbitra/          v1: 9 docs about a fictional SaaS product
├── corpus/orbitra_v2/       v2: 32 docs incl. a stale FAQ, a legacy API page and two community pages
├── datasets/                golden_v1 (46 Qs) · golden_v2 (156 Qs, dev/test) · judge_calibration_v1 (60 claims)
├── configs/                 offline.yaml · offline-v2.yaml (CI gates) · openrouter-*.yaml · local-ollama.yaml
├── cassettes/               recorded real-model responses (replay = free, offline, exact)
├── baselines/               reference reports: offline (v1) · v1/ (retired) · v2/ (current)
└── vectors/                 the demo corpus's passage vectors, made ahead of time (python vercel_app.py)
migrations/                  0001 schema, HNSW + BM25 · 0002 trust · 0003 keys · 0004 jobs · 0005 embedding spaces
                             0006 tenants · 0007 job priority and progress
tests/                       unit/ · contract/ (shared store behaviour) · integration/ · pg/ · browser/
vercel_app.py                the public demo on Vercel: in-memory store, real models, open for questions
```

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
- **Split questions, but keep searching them whole.** A cross-encoder scores passages
  against the whole question, so one part of a two-part question can crowd the other's
  passage out of the context ([measured](evaluation.md#question-splitting)). With splitting
  on, each part is searched and reranked on its own, and the rankings are merged in rounds:
  first every ranking's best passage, so each part is represented whatever the context
  size, then two passages from the whole question for each one from a part. The whole
  question stays in because searching only the parts lost recall offline (multi-hop
  Recall@5 0.882 → 0.853): a split can add passages, but cannot push out what the unsplit
  search ranks near the top. Confidence is the best ranking's, since one well-supported part
  is enough to attempt an answer and the model says what the sources do not cover.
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
- **A web page without a build step.** The page is an HTML template and a few static files
  that the API serves itself, so it ships, versions and deploys with the service and needs
  no Node toolchain. Plain DOM code keeps it small enough to review, and allows a strict
  Content-Security-Policy: no inline code and nothing from other origins, so even injected
  markup could not run. Server text is only ever inserted as text. Questions are shared in
  the URL fragment (`#q=`), which browsers never send, because access logs by default hold
  only a question's hash.
- **Fast hashes for API keys.** Keys carry 256 random bits, so there is nothing to
  brute-force and a slow password hash would only add latency to every request. Only a
  SHA-256 is stored, and the 8-character prefix makes lookup a single indexed read.
- **Evaluate the evaluator.** An LLM judge is itself a model with failure modes, so it comes
  from a different family than the generators, and it is scored against labelled claims
  before its numbers are trusted. Every judge input change was re-scored, and every changed
  verdict was audited. Thresholds are tuned on dev and reported on test, so the published
  numbers are not fitted to themselves.

## Testing

```bash
pytest                    # unit + integration: offline, in-memory store, fake providers (~12 s)
pytest -m pg              # Postgres: starts ParadeDB via testcontainers (or set HRAG_TEST_DATABASE_URL)
pytest -m browser         # the web page in headless Chromium: pip install -e ".[dev,browser]"; playwright install chromium
pytest -m network         # the demo's vector file matches its corpus (downloads the cl100k tokenizer)
mypy src tests && ruff check src tests && ruff format --check src tests
```

| Area | What is covered |
|---|---|
| Chunking | Chunks are exact slices of the text; token-limit, overlap and section-boundary invariants (property-style, several seeds); code fences; abbreviations; hard splits down to character windows. |
| RRF | Exact scores, weights, deterministic ties, duplicate handling, items in both lists beating items in one. |
| BM25 | Hand-computed scores, IDF, removals keeping statistics consistent. |
| Stores | One **contract suite** run against both backends: replace semantics, cascades, filters, queries that look like query syntax, dimension guards, and embedding spaces (writes must cover every live space, a backfill that never overwrites, activation, rollback, drop). Postgres rankings are also checked against the in-memory backend as an oracle. Tenants: the same `doc_id` in two tenants stays apart in every read, search, count and delete; a write cannot mix tenants; backfills and smoke tests span them. Postgres: the upgrade puts existing keys, jobs and documents in `default`, check constraints reject an id that does not match its tenant, BM25 keeps its TopK plan with the tenant filter, HNSW is used at 3,000 rows and a three-chunk tenant gets exactly its own three; a 3,072-dimension space matches the in-memory oracle to 1e-6, 4,001 is refused, and a switch to a large model backfills, activates and passes its smoke test. |
| BM25 parity | On all 46 golden v1 questions, ParadeDB and the in-memory index agree on the top-1 lexical hit 100% of the time and share 94.8% of the top 5 and 98.3% of the top 10. The full offline eval on Postgres produces the same summary and the same 46 answers as in memory. Thresholds sit just below these numbers, so an image upgrade that changes rankings fails. |
| Retrieval | Score lineage, filters, weights, dense outage (continue on BM25), reranker outage (confidence 0), storage errors not swallowed. |
| Question splitting | Parsing the model's parts (code fences, an array inside an object, duplicates, the cap, unparseable replies); falling back to the whole question on a provider error or a single part; the merge taking every ranking's best first, then weighted turns, skipping repeats; a part's own search bringing back the passage the whole question ranked out of the context; the answer prompt containing every part's best passage; a question that does not split producing the same prompt as splitting off; `subqueries` in the API response; the offline model's rule-based splitter. |
| Follow-ups | The rewrite's prompt (citations stripped, long answers clipped, only the latest turns), parsing its reply, no call without history, the question as asked when the rewrite fails or is empty; the rewritten question searched and answered while the conversation never reaches the answer prompt; `standalone_question` in the response and the stream's first event; history over HTTP and its limit. |
| Generation | Citation verification edge cases, abstention gate, prompt-injection escaping, budgeted context, concurrency limit, adapter request mapping (OpenAI-compatible and Anthropic). |
| API | Ingest → query → delete over ASGI; validation; request-id propagation; 503 and 500 mapping without leaking internals; structured logs. Also against real Postgres. |
| Evals | Metric maths (percentiles checked against numpy), dataset integrity (including `also` quotes), dev/test split selection, alternative spellings, forbidden-content detection, determinism across runs, record → replay identity, loud failure on replay misses, gate messages, calibration on dev, CLI. |
| Jobs | One **contract suite** for both queues: FIFO, exclusive concurrent claims, owner-only completion, backoff before retry, dead-letter and manual retry, takeover after an expired lease, failure when the last lease expires, stats. Worker: outcomes, retry after a provider outage, no retry for bad input, attempts running out, the heartbeat keeping a lease through slow work, the run loop. API: 202 → poll → succeeded, `wait=true`, queue depth in `/readyz`, scopes and `submitted_by`, and the in-process worker under the real lifespan. Postgres: ten workers on six jobs, the lease check constraint, `worker --once` and `jobs` commands. Priorities claimed highest first, progress recorded per document and visible while a job runs, and jobs seen only by their tenant, on both queues. |
| Streaming | Releaser: for 22 hand-written edge cases and 600 random texts, any chunking streams exactly the sentences full verification keeps, rebuilds the same text, and never releases an uncited sentence; citations after the full stop and citation-only lines are waited for; `reject` releases nothing early. Answerer: the streamed answer, verification, context and trace stages equal `answer()` for the same output; event order; repairs as `revised`; gate and model abstentions; a mid-stream failure; closing early closes the model stream and frees the generation slot; providers without streaming. Adapters: OpenAI-compatible deltas, usage on the final chunk, `stream_usage=false`, errors, closing the HTTP stream early; Anthropic text stream and final message. Cassette: streamed and plain calls share a recording. API: SSE format and headers, `done` equal to `POST /v1/query`, `error` events without internal details, pre-stream failures as plain HTTP errors, validation, scopes and rate limits, logs, and client disconnects under both ASGI 2.3 and 2.4 closing the model stream. |
| Embedding spaces | Router: the first space comes from the first model, a cached view with refresh, missing embedders named, prefixes part of a space's identity, BM25 fallback without the active model. A full switch in memory while serving: writes during the build, resumable backfill, refusal before completion, smoke test with a baseline, replicas switching only after `refresh_s`, standby still written, rollback, drop. The smoke test blocking a broken model unless forced; a write racing a new space retried without re-embedding for the old one; writes racing a backfill and an activation leaving no gaps; `/readyz`. Postgres: the 0005 upgrade of a single-space database (vectors moved, nothing re-embedded, prefixes adopted, same rankings, fingerprints upgraded); the planner using each space's partial HNSW index at 3,000 chunks, with and without a filter; `migrate` accepting any live space; a switch under concurrent writes, one writer with a stale view; a failed concurrent index build rebuilt; every `embeddings` command. Mutations of the write check and of the never-overwrite rule fail the suite. Vector files: vectors survive the file exactly and rebuilds are byte-identical; files for another model, size or prefix, or damaged ones, are refused and fall back to live embedding; a corpus ingested from the file searches exactly as one embedded live; `vectors build` reuses and prunes; the demo's file covers every passage of its corpus. |
| Load testing | Simulated latency matches its median and p95 (20,000 samples); delays wrap only fake providers; a delayed stream spreads generation time; Poisson arrivals at the requested rate; the budget guard counts in-flight requests at the worst price; full runs against the app for `/v1/query` and `/v1/query/stream` with stage timings and first-sentence times; errors counted by status and stopping the run; the budget stopping it before the cap; the seeder's one chunk per section, and `bench seed` on Postgres rebuilding the index. Postgres: BM25 queries use pg_search's Top-K scan (and the old ordering does not); searches run without parallel workers unless configured; the planner uses each space's HNSW index at 3,000 chunks. |
| Auth | Questions without a key when public: per-address limits (streaming included), the first address of a proxy list, the address header trusted only when configured, no ingest or delete, a bad key still a 401; full limit buckets dropped, limited ones kept. Key format, hashing and constant-time match; scopes per route, with `admin` implying all; 401 for missing, malformed, unknown, tampered and revoked keys; 403 for a missing scope; 429 with `Retry-After` and per-key buckets that refill; `X-API-Key` alternative; logs name the key but never contain it; last use recorded at most once a minute; Postgres key table, check constraints, and the `keys` CLI. |
| Trust tiers | Default exclusion in the store query and per-request opt-in; reserved `trust` metadata; front matter; fingerprints of official documents unchanged across the upgrade; migration `0002` tags existing Postgres rows so the indexed filter finds them; API labels each source; `/v1/retrieve` stays unfiltered; a trust filter without the opt-in is a 422. |
| Web page | The page carries its settings, escaped so a title or example containing `</script>` cannot break out; strict headers on the page and its files; turning it off; served without a key and kept out of the OpenAPI schema; every element the script looks up exists in the page; no inline script, style or event handlers; no HTML sinks (`innerHTML`, `insertAdjacentHTML`, `document.write`, `eval`); no URLs to other sites. In headless Chromium against a real server: a streamed answer whose every citation is listed, highlighting and the line from sentence to passage both ways, the plain answer equal to the streamed one, an abstention, a follow-up sent with its history and New conversation, night mode remembered across a reload, a phone-width page without sideways scrolling, and the key prompt rejecting a wrong key and retrying with the right one. Every test fails on a console error, an uncaught exception or a policy violation; planting either kind of bug in the page fails the suite. |
| Judge | The judge sees the question and "Title > Section" passages; unparseable verdicts fall back to the raw-text lexical score; the judge inherits the generator's key unless it has its own; `judge-check` scoring, including an always-"supported" judge (accuracy 0.467, recall 0). |

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs lint, types and tests on
Python 3.11–3.13, the Postgres suite, the browser tests with the demo-vectors check, and the
offline eval gate, publishing the report to the job summary.
