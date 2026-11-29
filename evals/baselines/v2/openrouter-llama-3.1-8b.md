# Eval report `20261129T143025Z-6efae1e7`

- Dataset: **orbitra-golden** v2.0 (89 examples: 59 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `meta-llama/llama-3.1-8b-instruct`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `6efae1e7179ba291` - git `e979b75`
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
| Groundedness (llm_judge) | 0.948 |
| Groundedness, lexical | 0.905 |
| Citation precision | 0.973 |
| Answer fact hit rate (must_include) | 0.881 |
| Forbidden content rate (must_not_include) | 1.000 |
| Answers that lost an uncited sentence | 0.039 |
| Answers that needed a citation repair call | 0.079 |
| Abstention accuracy | 0.944 |
| Abstention precision / recall | 0.903 / 0.933 |
| False abstention rate | 0.051 |
| Latency p50 / p95 (ms) | 2.6 / 4.2 |
| Total cost | $0.1494 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1460 |
| `meta-llama/llama-3.1-8b-instruct` | $0.0034 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.02 | 0.03 |
| retrieve_dense | 0.13 | 0.19 |
| retrieve_lexical | 0.10 | 0.20 |
| fuse | 0.20 | 0.27 |
| rerank | 0.12 | 0.15 |
| generate | 0.05 | 0.07 |
| verify_citations | 0.06 | 0.11 |
| repair_citations | 0.04 | 0.06 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.926 | 1.000 |
| exception | 14 | 0.964 | 1.000 | 0.929 | 0.923 |
| false-premise | 4 | 1.000 | 0.750 | 0.750 | 0.833 |
| injection | 1 | 1.000 | 0.500 | 1.000 | 0.500 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 0.944 |
| multi-hop | 11 | 0.955 | 1.000 | 0.909 | 0.850 |
| numeric | 3 | 1.000 | 0.778 | 0.667 | 0.500 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-hop | 40 | 1.000 | 0.946 | 0.975 | 0.962 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (5)

- `e-snowflake-singapore` - abstained on answerable: _Can an Enterprise workspace in ap-southeast use Snowflake data sharing?_
- `f-bug-bounty` - abstained on answerable: _How much does Orbitra's bug bounty programme pay for a critical vulnerability?_
- `n-pro-annual-10` - abstained on answerable: _What would 10 Pro seats cost for a whole year when paying annually?_
- `u-ingest-throughput` - answered unanswerable: _How many events per second can the HTTP Events API ingest?_
- `u-saved-queries-removed` - answered unanswerable: _What happens to saved queries when their author is removed from the workspace?_
