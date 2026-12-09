# API

Endpoints, responses and errors; streaming; how answers are verified and when the system
abstains; authentication; the web page. Running the service is covered in
[operations](operations.md).

## Endpoints and responses

| Method & path | Purpose |
|---|---|
| `POST /v1/ingest` | Queue up to 256 documents: **202** with a job. `priority` (−10 to 10, default 0) puts urgent batches first. `?wait=true` ingests within the request (200). Idempotent: unchanged documents are skipped without re-embedding. |
| `GET /v1/jobs/{job_id}`, `GET /v1/jobs?status=` | An ingest job's status, its progress document by document while it runs, and each document's outcome; recent jobs, `status=failed` being the dead-letter list. |
| `POST /v1/query` | Grounded answer with citations, or an explicit abstention. |
| `POST /v1/query/stream` | The same answer as server-sent events, one verified sentence at a time. |
| `POST /v1/retrieve` | Retrieval only: scored candidates with dense, lexical, RRF and rerank lineage. |
| `GET` / `DELETE /v1/documents/{doc_id}` | Inspect or remove a document and all of its chunks. |
| `GET /` | [The web page](#the-web-page) for asking questions. Loading it needs no key. |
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

- `sources`: the passages shown to the model, each with a `cited` flag, its `trust` tier
  and, when the question was split, `subquery`: the index in `subqueries` of the search that
  found it;
- `retrieval_confidence` and `degraded`: components skipped for this query;
- `subqueries`: the searches run when the question was split into parts
  (`HRAG_GENERATION__DECOMPOSE_QUESTIONS`), the question itself first; empty when it was
  searched whole;
- `standalone_question`: with `history`, the follow-up as rewritten and searched
  ([follow-up questions](#follow-up-questions));
- `verification`: what the citation checker removed or dropped;
- `trace`: per-stage timings, token usage and cost, unless `include_trace: false`.

Errors use one JSON shape `{request_id, error, detail}`. A model outage returns 503
`upstream_model_unavailable`. Internal details such as upstream URLs and SQL errors are logged
and never returned.

## Follow-up questions

The server keeps no conversation. To ask a follow-up, send the earlier turns with it, oldest
first:

```bash
curl -s localhost:8000/v1/query -H 'content-type: application/json' -d '{
  "question": "and how is that plan priced?",
  "history": [{"question": "Which plan do I need for SAML SSO?",
               "answer": "SAML SSO is part of the Enterprise plan. [plans:c0002]"}]
}' | jq '.standalone_question'
```

- **The follow-up is rewritten first.** One small model call turns it into a question that
  stands on its own, here something like "How is the Enterprise plan priced?". That question
  is returned as `standalone_question` (and in the stream's `retrieval` event), and it is
  what gets searched, split and answered.
- **Earlier answers only explain the question.** They are used to work out what "it" or
  "that plan" means, and never reach the answer prompt, so nothing in them can be repeated
  as fact without a passage behind it.
- **Bounded.** Up to 20 turns can be sent; the last `HRAG_GENERATION__HISTORY_TURNS` (4) are
  used, each answer clipped to 600 characters for the rewrite. Requests without `history`
  make no extra call. The trace shows the rewrite as `condense_question`.
- **Best-effort.** If the rewrite fails or returns nothing usable, the question is searched
  as asked.
- Send each earlier turn's `standalone_question`, when there is one, as its `question`. Then
  a third follow-up does not depend on resolving the second. The web page does this.

## Streaming answers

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
| `retrieval` | First, before the model is called | The passages the answer will be grounded in, `subqueries` if the question was split, and `standalone_question` if a follow-up was rewritten. `cited` is false until `done`. `generating: false` means the gate abstained and `done` follows at once. |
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
  refusal is never "repaired". If the repair call fails, the already-verified answer is
  served instead of an error. The dropped sentences are not returned to API clients, because they are unverified
  text.
- **Trust tiers.** A document is `official` (the default) or `community`, set in the ingest
  request or in markdown front matter (`trust: community`). The tier is copied onto every
  chunk. Answers filter on `trust = official` in the store query itself, so community chunks
  cannot take reranker slots or raise the confidence that lets a question past the gate. A
  request can opt in with `include_community: true`, and the server default is
  `HRAG_GENERATION__INCLUDE_COMMUNITY_SOURCES`. `/v1/retrieve` always searches everything, and
  each returned source says which tier it is. Citations prove attribution, not truth (see
  [the benchmark](evaluation.md#benchmark-results)).
- The prompt marks `<source>` content as untrusted data. Text inside a document that tries to
  close or forge a `<source>` tag is escaped (tested).

Every answer is a `GroundedAnswer`. Its validators make a non-abstained answer without a
verified citation, or an abstention without the canonical message, impossible to construct.

## Authentication and rate limits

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

**Tenants.** Every key belongs to a tenant: `default`, unless it was created with
`--tenant`. Everything a key does stays inside its tenant. It ingests into it, searches and
answers from its documents only, and sees only its own jobs; another tenant's document or
job is reported as not found (404). Tenants can use the same `doc_id` without touching each
other. The filter is part of every store query, as trust tiers are, so another tenant's
passages are never candidates, for the answer or for the confidence gate.

```bash
hybrid-rag keys create --name acme-app --scope query --tenant acme
hybrid-rag keys static --name acme-edge --scope query --tenant acme   # adds "tenant" to the entry
hybrid-rag ingest docs/acme --tenant acme                             # also: search, jobs list
```

Tenant names are lowercase letters, digits, `-` and `_`, up to 63 characters. Existing data
belongs to `default` after migration 0006, without being rewritten. One thing is shared: BM25
term statistics (how common each word is) are computed over all tenants, so one tenant's
documents shift another's lexical scores slightly, though never what it can see.

| Status | `error` | When |
|---|---|---|
| 401 | `unauthorized` | No key, a malformed or unknown key, or a revoked key. Sent with `WWW-Authenticate: Bearer`. |
| 403 | `forbidden` | The key is valid but lacks the route's scope. |
| 429 | `rate_limited` | The key is over its rate. `Retry-After` says when to try again. |

Each key has a token bucket: `HRAG_AUTH__REQUESTS_PER_MINUTE` (default 60), which a key can
override, with bursts of up to `HRAG_AUTH__BURST` (default 20). Successful responses carry
`X-RateLimit-Limit` and `X-RateLimit-Remaining`.

**Questions without a key.** For a public demo, `HRAG_AUTH__PUBLIC_QUERY=true` lets requests
without a key use the `query` routes, each client address limited to
`HRAG_AUTH__PUBLIC_REQUESTS_PER_MINUTE` (default 10). Ingest and delete still need a key. A
request that presents a key, even an invalid one, is checked as a key. Behind a proxy, set
`HRAG_AUTH__CLIENT_IP_HEADER` to the header it puts the caller's address in, but only if the
proxy overwrites that header, or callers can choose their own limit.

## The web page

`GET /` serves a page for asking questions, built on the endpoints above. It is plain HTML,
CSS and JavaScript in `src/hybrid_rag/ui/`: no build step, and no third-party code or fonts.

- **Answers as they stream.** Sentences appear as `/v1/query/stream` releases them, each
  with a numbered mark per citation. Pointing at a sentence, or tabbing to one of its marks,
  highlights the passages it cites and draws a line to each; pointing at a passage does the
  reverse. A mark scrolls to its passage. Stop, or Escape, cancels the request, which also
  stops the model.
- **Why, not just what.** An abstention says in plain words which of the four reasons applied.
  Under an answer: the best passage's relevance against the threshold, what the citation
  check removed, and, folded away, each stage's time and each model's tokens and cost.
- **The passages shown to the model**, in the order it saw them, with the cited ones marked.
  When the question was searched in parts, the parts are listed and each passage says which
  search found it.
- **Links to a question.** After asking, the address becomes `/#q=<question>`, and opening
  it asks again. Browsers do not send the fragment to the server, so questions stay out of
  access logs.
- **Follow-ups.** Once an answer is done, the box asks for a follow-up. The page sends the
  earlier turns with it (up to 8), lists them above the answer, and says what was searched
  when the question was rewritten. "New conversation", or reloading the page, starts over.
- **Keys.** With auth on, and questions not open to everyone, the page asks for a key with
  the `query` scope and keeps it for the tab (`sessionStorage`), or on the device if
  "Remember" is ticked. A 401 asks again and
  retries the question. The key is sent only to this server, in the `Authorization` header.
- **Light and night themes.** The page follows the system setting; the switch in the header
  overrides it, and the choice is remembered.

The page and its files are sent with a strict policy, so injected markup could not run:

```text
Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self';
  img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none';
  frame-ancestors 'none'
X-Content-Type-Options: nosniff
Referrer-Policy: no-referrer
```

There is no inline script or style, and the client inserts text from the server as text,
never as HTML; tests check both. Browser tests drive the page in headless Chromium against a
real server with the offline models (`pytest -m browser`): streaming, citations and the lines
to their passages, the plain answer matching the streamed one, abstentions, follow-ups,
themes, the key prompt and a phone-sized screen. Every one of them also fails on a console
error, an uncaught exception or a policy violation. `HRAG_UI__ENABLED=false` turns the page off,
`HRAG_UI__TITLE` names it, and `HRAG_UI__EXAMPLE_QUESTIONS` offers questions on the empty
page ([configuration](operations.md#configuration)).
