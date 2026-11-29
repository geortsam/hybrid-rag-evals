# Hybrid RAG with grounded citations and an evaluation harness

[![CI](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/geortsam/hybrid-rag-evals/actions/workflows/ci.yml?query=branch%3Amain)

A retrieval-augmented generation service that **only answers what its documents support**:

- **Hybrid retrieval**: dense vectors (pgvector HNSW) and BM25 (ParadeDB `pg_search`), fused with
  Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Strict inline citations** in the form `[doc_id:chunk_id]`. Each one is checked against the
  passages the model was actually shown; unsupported sentences and invented ids are removed.
- **Explicit abstention** (`Insufficient evidence in the provided documents`) when retrieval
  confidence is below a calibrated threshold, when the model declines, or when nothing survives
  citation checks.
- **A deterministic evaluation harness**: Recall@k, MRR, groundedness, citation precision,
  abstention accuracy, and p50/p95 latency on a golden dataset that includes unanswerable
  questions. CI runs it on every change as a quality gate.
- **Pluggable model providers**: any OpenAI-compatible endpoint (Ollama, vLLM, TGI, LiteLLM,
  OpenAI), the native Anthropic API, local or HTTP cross-encoders, and deterministic offline
  fakes that let the full stack run without a network.
- **Structured JSON telemetry** for every request: latency per stage, tokens per model,
  estimated cost, abstention reason, and what the citation check found.

Python 3.11+, FastAPI, Pydantic v2, `mypy --strict`, 248 tests (232 offline in about 5 s,
plus 16 against a real Postgres).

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
        R1["POST /v1/ingest"]
        R2["POST /v1/query"]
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
    R1 --> ING --> STORE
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
├── retrieval/               RRF (pure function) · HybridRetriever with fail-open/fail-closed policy
├── generation/              prompt assembly · abstention gate · citation verifier · answerer · fake LLMs
├── providers/               embedding / rerank / chat protocols + OpenAI-compat, Anthropic, cross-encoder
├── observability/           structlog JSON logging · per-stage timing · provider-reported or table cost
├── api/                     app factory · DI container · middleware · error mapping · routes
└── evals/                   dataset integrity · metrics · groundedness · cassettes · runner · reports
evals/
├── corpus/orbitra/          9 docs about a fictional SaaS product
├── datasets/golden_v1.yaml  46 questions (34 answerable incl. multi-hop, 12 unanswerable)
├── configs/                 offline.yaml (CI gate) · openrouter-*.yaml (cloud) · local-ollama.yaml
├── cassettes/               recorded real-model responses (replay = free, offline, exact)
└── baselines/               committed reference reports for `eval compare`
migrations/0001_init.sql     documents, chunks, HNSW + BM25 indexes, pinned embedding space
tests/                       unit/ · contract/ (shared store behaviour) · integration/ · pg/
```

---

## Quickstart

### 1. Fully offline (about 30 s, nothing to download beyond pip)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # 232 tests, offline, ~5 s
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/offline.yaml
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
`--profile local-llm` to start Ollama too.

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
| `POST /v1/ingest` | Upsert up to 256 documents. Idempotent: unchanged documents are skipped without re-embedding. |
| `POST /v1/query` | Grounded answer with citations, or an explicit abstention. |
| `POST /v1/retrieve` | Retrieval only: scored candidates with dense, lexical, RRF and rerank lineage. |
| `GET` / `DELETE /v1/documents/{doc_id}` | Inspect or remove a document and all of its chunks. |
| `GET /healthz`, `GET /readyz` | Liveness, and readiness (the store answers). |

```bash
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question": "What does error ORB-4012 mean?"}' | jq '.answer'
```

This is the actual output with the offline fakes (`HRAG_*__KIND=fake`) over `evals/corpus/orbitra`:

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

- `sources`: the passages shown to the model, each with a `cited` flag;
- `retrieval_confidence` and `degraded`: components skipped for this query;
- `verification`: what the citation checker removed or dropped;
- `trace`: per-stage timings, token usage and cost, unless `include_trace: false`.

Errors use one JSON shape `{request_id, error, detail}`. A model outage returns 503
`upstream_model_unavailable`. Internal details such as upstream URLs and SQL errors are logged
and never returned.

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
- The prompt marks `<source>` content as untrusted data. Text inside a document that tries to
  close or forge a `<source>` tag is escaped (tested).

Every answer is a `GroundedAnswer`. Its validators make a non-abstained answer without a
verified citation, or an abstention without the canonical message, impossible to construct.

---

## Evaluation harness

```mermaid
flowchart LR
    DS["golden_v1.yaml<br/>questions · evidence quotes · must_include · tags"] --> INT{"integrity check:<br/>every quote verbatim<br/>and unique in corpus"}
    CORP["corpus/*.md"] --> INT
    INT --> ING["ingest via the real pipeline"]
    ING --> RUN["answer every question<br/>through Container (same wiring as the API)"]
    CAS[("cassette<br/>record / replay")] <-.-> RUN
    RUN --> MET["metrics"] --> REP["JSON report + Markdown"]
    MET --> GATE{"quality gate"} -->|fail| CI["exit 1 → CI fails"]
```

### Dataset format

Relevance is labelled with **verbatim evidence quotes, not chunk ids**, so labels survive
re-chunking, which is exactly when retrieval quality most needs comparing. Loading fails if a
quote is missing from its document or appears more than once.

```yaml
- id: multihop-rate-limit
  question: When my token exceeds the rate limit, which HTTP status and Orbitra error code do I get?
  answerable: true
  evidence:
    - { doc_id: api,    quote: "When the limit is exceeded the API responds with HTTP 429 and a Retry-After header." }
    - { doc_id: errors, quote: "ORB-4290 means the per-token rate limit was exceeded." }
  reference_answer: HTTP 429 with error ORB-4290.
  must_include: ["429", "ORB-4290"]
  tags: [multi-hop, lexical]
```

Unanswerable items are mostly **on-topic distractors**: they share the corpus's vocabulary but
the specific fact is absent ("How long are audit logs retained on the *Starter* plan?", "What
does error *ORB-4044* mean?"). That is where RAG systems tend to hallucinate.

### Metrics

| Metric | Definition |
|---|---|
| **Recall@k** | Share of an item's evidence spans that have a covering chunk in the top k (a chunk covers a span if it is from the same document and overlaps at least 50% of the quote). Multi-hop items need *every* span. Macro-averaged over answerable items. |
| **MRR** | Mean of 1 / rank of the first relevant chunk (0 if none was retrieved). |
| **Groundedness** | Share of answer sentences supported by the passages *they cite*. `lexical` (default, deterministic): at least 60% of a sentence's content terms appear in its cited passages. `llm_judge`: the configured LLM labels each claim, and it can be recorded and replayed. |
| **Citation precision** | Share of cited chunks that are relevant according to the golden evidence. |
| **Answer fact hit rate** | Share of `must_include` facts present in the answer. An abstention on an answerable item scores 0. |
| **Abstention accuracy / precision / recall** | Abstaining counts as correct exactly when the item is unanswerable. Precision is the share of abstentions that were justified; recall is the share of unanswerable items caught. The **false abstention rate** is reported separately. |
| **Latency p50 / p95** | End-to-end time and per-stage time, interpolated the same way as numpy's default percentile. |

### Deterministic runs: modes and cassettes

| Mode | Behaviour |
|---|---|
| `live` | Calls the configured providers. With the offline fakes this is fully deterministic. |
| `record` | Calls the providers and writes every embedding, rerank, chat and judge response to a JSONL cassette, keyed by a hash of the exact request. |
| `replay` | Serves every call from the cassette; **a miss fails the run**. Any change to prompts, chunking or models shows up as a miss instead of silently reusing stale outputs. |

Embedding vectors are rounded before they are returned even in `record` mode, so a recording
and its replay see identical inputs. That is tested: replayed metrics equal recorded metrics
exactly. A real-model benchmark recorded once can then be reproduced in CI with no GPU and no
API key.

### Commands

```bash
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/offline.yaml   # JSON + MD report, exit 1 on gate failure
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/openrouter-sonnet-5.5.yaml  # replays the recorded cloud run, no key
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/local-ollama.yaml --mode record
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/local-ollama.yaml --mode replay
hybrid-rag eval calibrate evals/datasets/golden_v1.yaml -c evals/configs/offline.yaml  # sweep min_rerank_score
hybrid-rag eval compare evals/baselines/offline.json evals/reports/<run>.json           # metric deltas
```

Every report records the git SHA, model names and a **settings fingerprint**: a hash of
everything that affects results and nothing operational (URLs, keys, timeouts). Two reports
are therefore known to be comparable.

---

## Benchmark results

### Offline baseline (deterministic fakes, used as the CI regression gate)

The stack here is a feature-hashing embedder, a lexical-overlap "reranker" and an extractive
"LLM" that quotes the best-matching source sentences. **It measures the pipeline's logic, not
model quality.** Each run takes about 1 s and gives the same numbers every time. Source:
[`evals/baselines/offline.md`](evals/baselines/offline.md).

| Metric | Value |
|---|---|
| Recall@1 / @3 / @5 / @10 | 0.868 / 0.912 / 0.941 / 0.971 |
| MRR | 0.934 |
| Groundedness (lexical) | 1.000 |
| Citation precision | 0.826 |
| Answer fact hit rate | 0.647 |
| Abstention accuracy | 0.717 |
| Abstention precision / recall | 0.476 / 0.833 |
| False abstention rate | 0.324 |
| Latency p50 / p95 | 2.8 ms / 4.6 ms (in-process, no network) |

| Tag | n | Recall@5 | MRR | Abstention acc. |
|---|---|---|---|---|
| lexical | 21 | 0.950 | 1.000 | 0.762 |
| paraphrase | 14 | 0.929 | 0.839 | 0.500 |
| multi-hop | 3 | 0.667 | 1.000 | 0.000 |
| distractor | 10 | n/a | n/a | 0.800 |
| out-of-domain | 2 | n/a | n/a | 1.000 |

What these numbers show:

- **Retrieval is strong where words match**: lexical MRR is 1.0, and error codes and prices are
  found first. Hybrid fusion is doing its job.
- **Abstention is the weak axis, and calibration shows why.** `eval calibrate` runs generation
  once with the gate disabled and then sweeps the threshold exactly:

  | `min_rerank_score` | Accuracy | False abstention | LLM calls skipped |
  |---|---|---|---|
  | 0.00 | 0.717 | 0.324 | 0% |
  | 0.25 (recommended) | 0.717 | 0.324 | 13% |
  | 0.50 | 0.717 | 0.324 | 33% |
  | 0.55 | 0.652 | 0.471 | 54% |

  Accuracy is flat from 0 to 0.5, so the gate is not causing the false abstentions. The
  conservative extractive "model" is: it declines paraphrased and multi-hop questions whose
  wording barely overlaps the source. Raising the threshold to 0.5 saves a third of LLM calls
  at no accuracy cost, and past 0.55 it starts hurting. The two distractors that get answered
  (`ORB-4044`, *Starter* audit logs) share almost every word with real passages; a lexical
  reranker cannot tell them apart, and a semantic cross-encoder should.

### Real models through OpenRouter

Recorded on 2026-11-29. All three runs share one retrieval stack, so only generation differs:

- embeddings `openai/text-embedding-3-small` (1536 d)
- reranker `cohere/rerank-v3.5`
- `cl100k_base` chunks of 300 tokens with 40 overlap
- `min_rerank_score = 0.15`, calibrated as described below

Every model response is in [`evals/cassettes/openrouter.jsonl`](evals/cassettes/openrouter.jsonl),
so these numbers replay exactly, for free and without a key:

```bash
hybrid-rag eval run evals/datasets/golden_v1.yaml -c evals/configs/openrouter-sonnet-5.5.yaml
hybrid-rag eval calibrate evals/datasets/golden_v1.yaml -c evals/configs/openrouter-sonnet-5.5.yaml
```

Sources: [`openrouter-*.json`](evals/baselines) (replayed reports),
[`openrouter-*.live.json`](evals/baselines) (the live runs the latencies come from) and
[`openrouter-calibration.md`](evals/baselines/openrouter-calibration.md).

| Metric | Claude Sonnet 5.5 | Claude Haiku 5.5 | Llama 3.1 8B |
|---|---|---|---|
| Recall@1 / @5 / @10 | 0.956 / 1.000 / 1.000 | 0.956 / 1.000 / 1.000 | 0.956 / 1.000 / 1.000 |
| MRR | 1.000 | 1.000 | 1.000 |
| Groundedness (lexical) | 0.971 | 0.985 | 0.985 |
| Citation precision | 0.931 | 0.946 | 1.000 |
| Answer fact hit rate | 1.000 | 1.000 | 0.985 |
| Answers that lost an uncited sentence | 0.000 | 0.000 | 0.000 |
| Answers that needed a repair call | 0.100 | 0.050 | 0.025 |
| Abstention accuracy | 1.000 | 1.000 | 1.000 |
| False abstention rate | 0.000 | 0.000 | 0.000 |
| Latency p50 / p95, live | 1.84 s / 3.41 s | 1.63 s / 2.98 s | 0.94 s / 1.57 s |
| ↳ `generate` p50 | 1.02 s | 0.78 s | 0.21 s |
| Cost per question, all calls | $0.0047 | $0.0021 | $0.0020 |
| ↳ rerank share | 42% | 93% | 98% |
| Gate | passed | passed | passed |

Two stages are identical for every model. In the live runs (one desktop, 4 questions in
flight), `embed_query` took about 380 ms at p50 and `rerank` about 380 ms. Everything in this
section cost **$1.53** of OpenRouter credit, measured on the key's usage counter. That covers
smoke tests, the calibration recordings, the citation-repair experiments and five rounds of
live runs.

What the numbers show:

- **Retrieval is saturated, and this dataset can't separate retrievers.** With real
  embeddings plus Cohere rerank, MRR is 1.000, compared with 0.934 for the offline fakes.
  Recall@1 is below 1 only because multi-hop questions need two passages. Nine short documents
  are too easy; a larger and harder golden set is the first item on the roadmap.
- **Abstention is done by the models, not by the gate.** With the gate disabled, all three
  models answered all 34 answerable questions and replied with the exact abstention phrase to
  all 12 unanswerable ones. That includes the 8B model. No reranker threshold could have done
  this alone:
  - The hardest distractor (*"How long are audit logs retained on the Starter plan?"*) scores
    0.750, which is higher than 7 of the 34 answerable questions.
  - The lowest-scoring answerable question scores 0.318, so the default of 0.35 would have
    refused it.

  Accuracy is flat from 0.00 to 0.30. Setting 0.15, the middle of that range, skips the LLM
  for 6 of 46 questions (the out-of-domain ones and four distractors) at no accuracy cost.
  Caveat: the threshold was tuned on the same 46 questions it is reported on, with no
  held-out split.
- **The main failure was citation scope, not hallucination, and a repair call fixes it.** A
  citation covers only the sentence it ends. The Claude models sometimes put one citation
  after two sentences, so the first sentence, often the one with the key fact, was dropped:

  > raw (Sonnet, `pagination`): *Each list endpoint response includes a next_cursor field.
  > Pass that value as the cursor query parameter to fetch the next page [api:c0002].*
  > served before: *Pass that value as the cursor query parameter to fetch the next page
  > [api:c0002].*
  > served after repair: *Each list endpoint response includes a next_cursor field
  > [api:c0002]. Pass it as the cursor query parameter to fetch the next page [api:c0002].*

  Every missed answer fact for both Claude models came from this. The table compares
  independent recordings: two without the repair and three with it. Because the Claude models
  sample (next point), each recording is a different set of answers.

  | | Sonnet 5.5 | Haiku 5.5 | Llama 3.1 8B |
  |---|---|---|---|
  | Answers that lost a sentence, before | 10% · 5% | 5% · 7.5% | 2.5% · 2.5% |
  | Answers that lost a sentence, with repair | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
  | Answer fact hit rate, before | 0.941 · 0.971 | 0.941 · 0.971 | 0.985 · 0.985 |
  | Answer fact hit rate, with repair | 1.000 · 1.000 · 1.000 | 1.000 · 1.000 · 1.000 | 0.985 · 0.985 · 0.985 |
  | Answers that needed a repair call | 10% · 5% · 15% | 5% · 7.5% · 7.5% | 2.5% · 2.5% · 2.5% |

  Llama's one remaining miss (`refund-destination`) is also a dropped sentence. Its repair
  deleted the sentence instead of citing it, which the rules allow.

  A repair resends only the passages the answer cites plus the top two retrieved, not the
  whole context. That cut repair prompt tokens by 47%: for Sonnet, 1,358 → 738 against 1,172
  for a first answer. Re-running all nine recordings with the trimmed repair gave identical
  metrics, with drops at zero and the same answer-fact, groundedness and citation-precision
  scores. Repairs still show in the tail: Sonnet's p95 was 3.4 s in the live run where 15% of
  answers needed one, against 2.4 s without repairs. That run used full-context repairs, so
  trimmed ones should cost a little less.

  **A stricter prompt was tried first and not shipped.** It spelled out "one citation per
  sentence, no bare Yes/No" and avoided most drops at the source. But it made Llama 3.1 8B
  terser and caused it to cite the wrong chunk twice (groundedness 0.985 → 0.926). A replay of
  the original answers with only the repair added gave the results above with no regression,
  so the prompt is unchanged.
- **Lexical groundedness undercounts inference.** Four sentences across the three models fell
  below the 0.6 support threshold. Three of them are correct inferences, for example "monthly
  plans can be paid by credit card" from "bank transfers are available only on annual
  contracts". One is a real attribution gap: Llama cites the errors page for HTTP 429, which
  appears only in the API doc. Treat groundedness here as a lower bound.
- **"Temperature 0" is not guaranteed through a router.** OpenRouter drops `temperature` and
  `seed` for models that do not accept them, and both Claude models are among them. Two
  recordings of the same 34 answerable questions therefore differed in wording on 13 answers
  for Sonnet, 16 for Haiku and 1 for Llama, which honours both parameters. Between those
  recordings, metrics moved by up to 0.044: Haiku's groundedness was 0.941 in one and 0.985 in
  the other. This is why the published numbers come from a cassette: a single live run is a
  sample, not a benchmark.
- **The network hops and the reranker dominate latency and cost.** Embedding the query and
  reranking take about 0.76 s before generation starts. That is roughly 40% of Sonnet's p50 and
  80% of Llama's, so hosting the embedder and reranker next to the API is the biggest latency
  lever. Rerank is billed per search: OpenRouter reports $0.002 per call. That is 42% of
  Sonnet's cost per question and over 90% of Haiku's and Llama's, so for a small generator the
  reranker *is* the bill. Before you pick a cheaper LLM, check whether a self-hosted
  cross-encoder would save more.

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
| `HRAG_EMBEDDING__KIND` / `MODEL` / `DIMENSIONS` | `openai_compatible` / `nomic-embed-text` / `768` | The dimension is fixed by the migration. Changing model or dimension requires a re-index, and the migrator refuses to mix them. |
| `HRAG_EMBEDDING__QUERY_PREFIX` / `DOCUMENT_PREFIX` | empty | For asymmetric models (nomic: `search_query: ` / `search_document: `). |
| `HRAG_RERANKER__KIND` | `cross_encoder_local` | `http` (TEI, or Cohere-style for vLLM / Jina), `none`, `fake`. |
| `HRAG_LLM__KIND` | `openai_compatible` | `anthropic`, `fake`. |
| `HRAG_RETRIEVAL__DENSE_K` / `LEXICAL_K` / `RRF_K` | 50 / 50 / 60 | RRF constant 60, as in the original paper. |
| `HRAG_RETRIEVAL__RERANK_CANDIDATES` / `RERANK_TOP_N` | 30 / 8 | How many fused candidates the cross-encoder scores, and how many are returned. |
| `HRAG_ABSTENTION__MIN_RERANK_SCORE` | 0.35 | Calibrate per model with `eval calibrate`. Can be overridden per request. |
| `HRAG_GENERATION__MAX_CONTEXT_TOKENS` / `MAX_CONTEXT_CHUNKS` | 3000 / 8 | Prompt budget. |
| `HRAG_GENERATION__UNCITED_SENTENCE_POLICY` | `drop` | `reject` for zero tolerance. |
| `HRAG_GENERATION__CITATION_REPAIR_ATTEMPTS` | `1` | Re-cite calls before uncited sentences are dropped; `0` disables. |
| `HRAG_GENERATION__CITATION_REPAIR_EXTRA_SOURCES` | `2` | Top-ranked passages a repair sees besides the ones already cited; set to `max_context_chunks` to resend all. |
| `HRAG_GENERATION__MAX_CONCURRENCY` | 8 | Per-process limit on concurrent LLM calls. |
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

Other events include `http.request` (method, path, status, duration), `ingest.completed`,
`retrieve.completed`, `upstream.provider_error` and `app.started` (which models are wired).
Useful alerts: the abstention-reason mix, `verification.clean == false` (how often the model
needs repair), a non-empty `degraded` list, and per-stage p95.

---

## Testing

```bash
pytest                    # unit + integration: offline, in-memory store, fake providers (~5 s)
pytest -m pg              # Postgres: starts ParadeDB via testcontainers (or set HRAG_TEST_DATABASE_URL)
mypy src tests && ruff check src tests && ruff format --check src tests
```

| Area | What is covered |
|---|---|
| Chunking | Chunks are exact slices of the text; token-limit, overlap and section-boundary invariants (property-style, several seeds); code fences; abbreviations; hard splits down to character windows. |
| RRF | Exact scores, weights, deterministic ties, duplicate handling, items in both lists beating items in one. |
| BM25 | Hand-computed scores, IDF, removals keeping statistics consistent. |
| Stores | One **contract suite** run against both backends: replace semantics, cascades, filters, queries that look like query syntax, and dimension guards. Postgres rankings are also checked against the in-memory backend as an oracle. |
| BM25 parity | On all 46 golden questions, ParadeDB and the in-memory index agree on the top-1 lexical hit 100% of the time and share 94.8% of the top 5 and 98.3% of the top 10. The full offline eval on Postgres produces the same summary and the same 46 answers as in memory. Thresholds sit just below these numbers, so an image upgrade that changes rankings fails. |
| Retrieval | Score lineage, filters, weights, dense outage (continue on BM25), reranker outage (confidence 0), storage errors not swallowed. |
| Generation | Citation verification edge cases, abstention gate, prompt-injection escaping, budgeted context, concurrency limit, adapter request mapping (OpenAI-compatible and Anthropic). |
| API | Ingest → query → delete over ASGI; validation; request-id propagation; 503 and 500 mapping without leaking internals; structured logs. Also against real Postgres. |
| Evals | Metric maths (percentiles checked against numpy), dataset integrity, determinism across runs, record → replay identity, loud failure on replay misses, gate messages, calibration, CLI. |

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
  chunker version, chunking settings and embedding model. Re-ingesting unchanged documents
  costs nothing, and any change that affects vectors forces a rebuild.
- **Evals reuse the API's wiring.** The runner builds the same `Container`, so what is measured
  is what is served. Retrieval is scored at depth `max(k)`, while the prompt stays capped by
  `max_context_chunks`.

---

## Limitations and roadmap

- No authentication or rate limiting. Put the service behind your gateway.
- No streaming responses. Citation verification needs the complete answer; streaming would
  mean verifying incrementally, per sentence.
- One active embedding space per database. Zero-downtime model migration (dual-write, then a
  switch) is not built yet.
- The golden set saturates with real models: retrieval and abstention both score 1.000. A
  larger, harder dataset with a held-out split for threshold calibration comes next.
- Lexical groundedness cannot judge paraphrase, inference or negation. Use `llm_judge` with a
  recorded cassette when that matters. NLI-based scoring is a natural next step.
- Ingestion is synchronous per request. For large corpora, move it to a queue.

---

## License

[MIT](LICENSE)
