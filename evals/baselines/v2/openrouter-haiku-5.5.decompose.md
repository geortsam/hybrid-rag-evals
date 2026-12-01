# Eval report `20261201T160402Z-b7fa2817`

- Dataset: **orbitra-golden** v2.1 (91 examples: 61 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `b7fa281710366703` - git `a8dadfb`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.852 |
| Recall@3 | 0.992 |
| Recall@5 | 0.992 |
| Recall@10 | 1.000 |
| MRR | 0.967 |
| Groundedness (llm_judge) | 0.925 |
| Groundedness, lexical | 0.841 |
| Citation precision | 0.929 |
| Answer fact hit rate (must_include) | 1.000 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.083 |
| Abstention accuracy | 0.989 |
| Abstention precision / recall | 1.000 / 0.967 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 4.2 / 10.2 |
| Total cost | $0.2354 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.2140 |
| `anthropic/claude-haiku-5.5` | $0.0214 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.05 |
| retrieve_dense | 0.22 | 0.64 |
| retrieve_lexical | 0.22 | 0.92 |
| fuse | 0.21 | 0.62 |
| rerank | 0.08 | 0.23 |
| decompose | 0.02 | 0.04 |
| generate | 0.03 | 0.05 |
| verify_citations | 0.06 | 0.14 |
| repair_citations | 0.03 | 0.04 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.963 | 0.500 |
| exception | 15 | 0.967 | 1.000 | 1.000 | 0.900 |
| false-premise | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| injection | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 0.972 |
| multi-hop | 11 | 0.955 | 1.000 | 1.000 | 0.955 |
| numeric | 3 | 1.000 | 0.833 | 1.000 | 1.000 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 0.885 |
| single-hop | 40 | 1.000 | 0.963 | 1.000 | 0.921 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 0.867 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (1)

- `u-okta-scim-plan` - answered unanswerable: _Which Okta plan is required for SCIM provisioning?_
