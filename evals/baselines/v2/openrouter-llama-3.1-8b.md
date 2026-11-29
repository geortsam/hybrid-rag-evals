# Eval report `20261129T185748Z-b2fcbc5b`

- Dataset: **orbitra-golden** v2.1 (91 examples: 61 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `meta-llama/llama-3.1-8b-instruct`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `b2fcbc5bb419a951` - git `1d96e64`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.852 |
| Recall@3 | 0.984 |
| Recall@5 | 0.992 |
| Recall@10 | 1.000 |
| MRR | 0.964 |
| Groundedness (llm_judge) | 0.958 |
| Groundedness, lexical | 0.915 |
| Citation precision | 0.982 |
| Answer fact hit rate (must_include) | 0.885 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.039 |
| Answers that needed a citation repair call | 0.091 |
| Abstention accuracy | 0.934 |
| Abstention precision / recall | 0.875 / 0.933 |
| False abstention rate | 0.066 |
| Latency p50 / p95 (ms) | 3.8 / 9.4 |
| Total cost | $0.1515 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1480 |
| `meta-llama/llama-3.1-8b-instruct` | $0.0035 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.02 | 0.04 |
| retrieve_dense | 0.21 | 0.31 |
| retrieve_lexical | 0.21 | 0.48 |
| fuse | 0.21 | 0.25 |
| rerank | 0.12 | 0.16 |
| generate | 0.05 | 0.08 |
| verify_citations | 0.06 | 0.12 |
| repair_citations | 0.04 | 0.05 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.926 | 1.000 |
| exception | 15 | 0.967 | 1.000 | 0.933 | 0.929 |
| false-premise | 5 | 1.000 | 0.900 | 0.600 | 1.000 |
| injection | 3 | 1.000 | 1.000 | 0.667 | 1.000 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 0.944 |
| multi-hop | 11 | 0.955 | 1.000 | 0.909 | 0.850 |
| numeric | 3 | 1.000 | 0.778 | 0.667 | 0.500 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-hop | 40 | 1.000 | 0.958 | 0.975 | 0.974 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (6)

- `e-snowflake-singapore` - abstained on answerable: _Can an Enterprise workspace in ap-southeast use Snowflake data sharing?_
- `f-bug-bounty` - abstained on answerable: _How much does Orbitra's bug bounty programme pay for a critical vulnerability?_
- `i-refund-90` - abstained on answerable: _Are refunds available for 90 days?_
- `n-pro-annual-10` - abstained on answerable: _What would 10 Pro seats cost for a whole year when paying annually?_
- `u-ingest-throughput` - answered unanswerable: _How many events per second can the HTTP Events API ingest?_
- `u-saved-queries-removed` - answered unanswerable: _What happens to saved queries when their author is removed from the workspace?_
