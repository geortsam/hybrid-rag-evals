# Eval report `20261129T122736Z-05ae20e2`

- Dataset: **orbitra-golden** v1.0 (46 examples: 34 answerable, 12 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-sonnet-5.5`
- Mode: `replay` - groundedness: `lexical` - settings fingerprint `05ae20e2cd421c2b` - git `n/a`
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
| Answer fact hit rate (must_include) | 0.941 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 1.8 / 2.8 |
| Total cost | $0.1148 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.03 |
| retrieve_dense | 0.07 | 0.12 |
| retrieve_lexical | 0.04 | 0.07 |
| fuse | 0.12 | 0.16 |
| rerank | 0.07 | 0.13 |
| generate | 0.03 | 0.05 |
| verify_citations | 0.06 | 0.19 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 10 | n/a | n/a | 1.000 | n/a |
| lexical | 21 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi-hop | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 14 | 1.000 | 1.000 | 1.000 | 0.929 |
| single-hop | 31 | 1.000 | 1.000 | 1.000 | 0.968 |
