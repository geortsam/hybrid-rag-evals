# Eval report `20261129T134110Z-886587dd`

- Dataset: **orbitra-golden** v1.0 (46 examples: 34 answerable, 12 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`
- Mode: `replay` - groundedness: `lexical` - settings fingerprint `886587dde4cc088e` - git `8518cb7`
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
| Citation precision | 0.946 |
| Answer fact hit rate (must_include) | 1.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.050 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 1.9 / 3.2 |
| Total cost | $0.0988 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.0920 |
| `anthropic/claude-haiku-5.5` | $0.0068 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.02 |
| retrieve_dense | 0.07 | 0.10 |
| retrieve_lexical | 0.04 | 0.06 |
| fuse | 0.12 | 0.13 |
| rerank | 0.07 | 0.09 |
| generate | 0.03 | 0.06 |
| verify_citations | 0.06 | 0.14 |
| repair_citations | 0.03 | 0.03 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 10 | n/a | n/a | 1.000 | n/a |
| lexical | 21 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi-hop | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 14 | 1.000 | 1.000 | 1.000 | 0.964 |
| single-hop | 31 | 1.000 | 1.000 | 1.000 | 0.984 |
