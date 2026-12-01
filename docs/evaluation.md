# Evaluation

How quality is measured, how far each measurement can be trusted, and the results. Every
number here comes from a report in [`evals/baselines/`](../evals/baselines), and the
real-model numbers replay from a cassette, for free and without a key.

## The harness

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

## Golden sets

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

## Dataset format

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

## Metrics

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

## The groundedness judge, and how far to trust it

The judge is a model from a **different family than every generator** (Gemini 3.8 Flash judging
Claude and Llama), so no model grades its own wording. It sees three things:
- the question;
- each claim;
- the passages that claim cites, headed by document title and section, exactly as the reranker
  sees them.

It answers under an explicit rubric. Paraphrase and arithmetic count as supported. An added
fact, a changed number, a flipped condition or a dropped qualifier make a claim unsupported.

`hybrid-rag eval judge-check` scores the judge against
[60 hand-labelled claims](../evals/datasets/judge_calibration_v1.yaml): 28 supported (verbatim,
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
a measure of truth. Source: [`judge-check.md`](../evals/baselines/v2/judge-check.md).

## Deterministic runs: modes and cassettes

| Mode | Behaviour |
|---|---|
| `live` | Calls the configured providers. With the offline fakes this is fully deterministic. |
| `record` | Calls the providers and writes every embedding, rerank, chat and judge response to a JSONL cassette, keyed by a hash of the exact request. Responses already in the cassette are reused, not paid for again. |
| `replay` | Serves every call from the cassette; **a miss fails the run**. Any change to prompts, chunking or models shows up as a miss instead of silently reusing stale outputs. |

Embedding vectors are rounded before they are returned even in `record` mode, so a recording
and its replay see identical inputs. That is tested: replayed metrics equal recorded metrics
exactly. A real-model benchmark recorded once can then be reproduced with no GPU and no API key.

## Commands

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

## Benchmark results

### Offline baselines (deterministic fakes, used as the CI regression gates)

The stack here is a feature-hashing embedder, a lexical-overlap "reranker" and an extractive
"LLM" that quotes the best-matching source sentences. **It measures the pipeline's logic, not
model quality.** Each run takes about a second and gives the same numbers every time. CI fails
if either gate fails. Sources: [`offline.md`](../evals/baselines/offline.md) and
[`v2/offline.md`](../evals/baselines/v2/offline.md).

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
[trust tiers](api.md#grounding-and-abstention-semantics)). Every response, judge verdicts included, is
in [`evals/cassettes/openrouter-v2.jsonl`](../evals/cassettes/openrouter-v2.jsonl). These numbers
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
[`evals/baselines/v2/`](../evals/baselines/v2) and
[`openrouter-calibration.md`](../evals/baselines/v2/openrouter-calibration.md). Everything on
OpenRouter, across the whole project, cost about **$4.06** of credit, load tests and the
question-splitting recordings included.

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
  [`*.community-optin.md`](../evals/baselines/v2), recorded with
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

### Question splitting

A cross-encoder scores each passage against the whole question, so in a question with two
parts, the part with the stronger match can push the other part's passage out of the context.
`generation.decompose_questions` asks the model to list the separate searches a question
needs; the question and each part are then searched and reranked on their own, and the
rankings are merged (see [Design](design.md#design-decisions)). Recorded on 2026-12-01 with
Claude Haiku 5.5 and the same stack. Splitting is off in the published numbers above.

| | Dev, off | Dev, on | Test, off | Test, on |
|---|---|---|---|---|
| Questions split | — | 17 of 65 | — | 26 of 91 |
| Recall@5 / @10 | 0.967 / 0.978 | 0.967 / **0.989** | 0.992 / 1.000 | 0.992 / 1.000 |
| MRR | 0.941 | 0.939 | 0.964 | 0.967 |
| Multi-hop recall@10 / fact hit rate | 0.833 / 0.833 | **0.917 / 1.000** | 1.000 / 1.000 | 1.000 / 1.000 |
| Answer fact hit rate | 0.978 | 0.978 | 1.000 | 1.000 |
| Groundedness (judge) | 0.975 | 0.972 | 0.917 | 0.925 |
| Abstention accuracy | 1.000 | 1.000 | 0.989 | 0.989 |
| Cost per question | $0.0019 | $0.0026 | $0.0018 | $0.0026 |

Dev has 6 answerable multi-hop questions, test has 11.

- **It fixes the failure it was built for.** Without splitting, Haiku answered "My requests
  fail with ORB-4012. Who can create a replacement token?" with *"The sources do not say
  which users or roles are allowed to create tokens."* The passage that says so scored 0.063
  against the whole question and ranked 12th, outside the 8-passage context. Searched on its
  own, "Which role can create a replacement token?" ranks it first, and the answer now says
  *"Admins create API tokens [api:c0000]"*. Asked whether an alert can go to an HTTPS endpoint
  and how to verify deliveries, Haiku used to answer only the second half; it now answers both.
- **The test split had nothing left to fix.** Haiku already found every fact there, and
  splitting changed no question's facts, recall or abstention. MRR rose slightly, and judged
  groundedness moved within the range seen between two recordings of the same setup.
- **The merged list holds fewer passages from each ranking.** For "Which plan do I need for
  SAML SSO, and how is that plan priced?" one labelled passage fell out of the top 10; the
  answer still gave both facts from another passage. One false-premise answer still corrected
  the premise and cited the right passage, but no longer stated "180 days".
- **What it costs.** The split call runs before retrieval on every question, including the
  roughly three in four that come back as a single part: p50 0.74 s, p90 0.86–0.90 s with Haiku
  through OpenRouter. The extra searches run concurrently, so they add little time, but each
  one is a rerank call, and reranking is most of the bill: $0.0018 → $0.0026 a question.

So it stays an opt-in: worth turning on where users ask questions that combine facts from
different documents, as support questions about an error and a permission often do. Reports:
[`openrouter-haiku-5.5.decompose.md`](../evals/baselines/v2/openrouter-haiku-5.5.decompose.md)
(test), [`.dev.md`](../evals/baselines/v2/openrouter-haiku-5.5.dev.md) and
[`.decompose-dev.md`](../evals/baselines/v2/openrouter-haiku-5.5.decompose-dev.md). They
replay from the cassette:

```bash
hybrid-rag eval run evals/datasets/golden_v2.yaml -c evals/configs/openrouter-haiku-5.5.yaml \
  --split dev --set generation.decompose_questions=true
```

### Earlier findings (golden v1, still in effect)

These were measured on v1. Its reports are kept in
[`evals/baselines/v1/`](../evals/baselines/v1). Its cassette was retired when the prompt's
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

[`evals/configs/local-ollama.yaml`](../evals/configs/local-ollama.yaml) runs the same pipeline on
fully local models (`nomic-embed-text`, `ms-marco-MiniLM-L-6-v2`, `llama3.1:8b`). No numbers are
published for it yet; record them with `--mode record`.
