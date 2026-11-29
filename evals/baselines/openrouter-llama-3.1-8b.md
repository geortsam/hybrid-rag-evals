# Eval report `20261129T124929Z-f9b6c8a1`

- Dataset: **orbitra-golden** v1.0 (46 examples: 34 answerable, 12 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `meta-llama/llama-3.1-8b-instruct`
- Mode: `replay` - groundedness: `lexical` - settings fingerprint `f9b6c8a1ec0d27ff` - git `2ea93cc`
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
| Groundedness | 0.985 |
| Citation precision | 1.000 |
| Answer fact hit rate (must_include) | 0.985 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.025 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 1.8 / 2.7 |
| Total cost | $0.0017 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.02 |
| retrieve_dense | 0.07 | 0.12 |
| retrieve_lexical | 0.04 | 0.07 |
| fuse | 0.12 | 0.14 |
| rerank | 0.08 | 0.12 |
| generate | 0.03 | 0.06 |
| verify_citations | 0.06 | 0.14 |
| repair_citations | 0.04 | 0.04 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 10 | n/a | n/a | 1.000 | n/a |
| lexical | 21 | 1.000 | 1.000 | 1.000 | 0.975 |
| multi-hop | 3 | 1.000 | 1.000 | 1.000 | 0.833 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 14 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-hop | 31 | 1.000 | 1.000 | 1.000 | 1.000 |
