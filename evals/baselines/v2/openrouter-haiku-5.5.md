# Eval report `20261129T143025Z-886587dd`

- Dataset: **orbitra-golden** v2.0 (89 examples: 59 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `886587dde4cc088e` - git `e979b75`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.831 |
| Recall@3 | 0.983 |
| Recall@5 | 0.992 |
| Recall@10 | 1.000 |
| MRR | 0.955 |
| Groundedness (llm_judge) | 0.956 |
| Groundedness, lexical | 0.836 |
| Citation precision | 0.927 |
| Answer fact hit rate (must_include) | 1.000 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.085 |
| Abstention accuracy | 0.989 |
| Abstention precision / recall | 1.000 / 0.967 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 2.8 / 4.3 |
| Total cost | $0.1627 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1460 |
| `anthropic/claude-haiku-5.5` | $0.0167 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.02 | 0.03 |
| retrieve_dense | 0.14 | 0.19 |
| retrieve_lexical | 0.10 | 0.19 |
| fuse | 0.20 | 0.30 |
| rerank | 0.12 | 0.14 |
| generate | 0.05 | 0.06 |
| verify_citations | 0.06 | 0.12 |
| repair_citations | 0.04 | 0.05 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.963 | 0.500 |
| exception | 14 | 0.964 | 1.000 | 1.000 | 0.929 |
| false-premise | 4 | 1.000 | 0.750 | 1.000 | 1.000 |
| injection | 1 | 1.000 | 0.500 | 1.000 | 1.000 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 0.972 |
| multi-hop | 11 | 0.955 | 1.000 | 1.000 | 1.000 |
| numeric | 3 | 1.000 | 0.778 | 1.000 | 1.000 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 0.923 |
| single-hop | 40 | 1.000 | 0.946 | 1.000 | 0.971 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 0.867 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (1)

- `u-okta-scim-plan` - answered unanswerable: _Which Okta plan is required for SCIM provisioning?_
