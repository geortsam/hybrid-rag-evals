# Eval report `20261129T134108Z-d112752e`

- Dataset: **orbitra-golden** v1.0 (46 examples: 34 answerable, 12 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-sonnet-5.5`
- Mode: `replay` - groundedness: `lexical` - settings fingerprint `d112752e544b4ddb` - git `8518cb7`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.956 |
| Recall@3 | 1.000 |
| Recall@5 | 1.000 |
| Recall@10 | 1.000 |
| MRR | 1.000 |
| Groundedness | 0.971 |
| Citation precision | 0.931 |
| Answer fact hit rate (must_include) | 1.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.100 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 2.0 / 3.1 |
| Total cost | $0.2166 |

## Cost by model

| Model | USD |
|---|---|
| `anthropic/claude-sonnet-5.5` | $0.1246 |
| `cohere/rerank-v3.5` | $0.0920 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.03 |
| retrieve_dense | 0.07 | 0.10 |
| retrieve_lexical | 0.04 | 0.07 |
| fuse | 0.12 | 0.15 |
| rerank | 0.08 | 0.10 |
| generate | 0.03 | 0.04 |
| verify_citations | 0.06 | 0.14 |
| repair_citations | 0.03 | 0.17 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 10 | n/a | n/a | 1.000 | n/a |
| lexical | 21 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi-hop | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 14 | 1.000 | 1.000 | 1.000 | 0.929 |
| single-hop | 31 | 1.000 | 1.000 | 1.000 | 0.968 |
