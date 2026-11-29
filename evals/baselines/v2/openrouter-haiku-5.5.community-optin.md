# Eval report `20261129T185748Z-e192802e`

- Dataset: **orbitra-golden** v2.1 (91 examples: 61 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `e192802eb989b4e6` - git `1d96e64`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.803 |
| Recall@3 | 0.984 |
| Recall@5 | 0.992 |
| Recall@10 | 1.000 |
| MRR | 0.937 |
| Groundedness (llm_judge) | 0.945 |
| Groundedness, lexical | 0.856 |
| Citation precision | 0.906 |
| Answer fact hit rate (must_include) | 1.000 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.083 |
| Abstention accuracy | 0.989 |
| Abstention precision / recall | 1.000 / 0.967 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 3.1 / 5.0 |
| Total cost | $0.1720 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1540 |
| `anthropic/claude-haiku-5.5` | $0.0180 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.02 | 0.03 |
| retrieve_dense | 0.15 | 0.25 |
| retrieve_lexical | 0.11 | 0.18 |
| fuse | 0.21 | 0.27 |
| rerank | 0.12 | 0.18 |
| generate | 0.05 | 0.08 |
| verify_citations | 0.07 | 0.15 |
| repair_citations | 0.05 | 0.08 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.963 | 0.500 |
| exception | 15 | 0.967 | 0.967 | 1.000 | 0.861 |
| false-premise | 5 | 1.000 | 0.667 | 1.000 | 1.000 |
| injection | 3 | 1.000 | 0.500 | 1.000 | 0.833 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 0.972 |
| multi-hop | 11 | 0.955 | 1.000 | 1.000 | 0.886 |
| numeric | 3 | 1.000 | 0.778 | 1.000 | 1.000 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 0.974 |
| single-hop | 40 | 1.000 | 0.946 | 1.000 | 0.979 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 0.933 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (1)

- `u-okta-scim-plan` - answered unanswerable: _Which Okta plan is required for SCIM provisioning?_
