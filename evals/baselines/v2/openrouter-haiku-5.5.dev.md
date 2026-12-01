# Eval report `20261201T160403Z-01ae44f1`

- Dataset: **orbitra-golden** v2.1 (65 examples: 45 answerable, 20 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`, judge `google/gemini-3.8-flash`
- Split: `dev` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `01ae44f1d39fcadc` - git `a8dadfb`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.833 |
| Recall@3 | 0.956 |
| Recall@5 | 0.967 |
| Recall@10 | 0.978 |
| MRR | 0.941 |
| Groundedness (llm_judge) | 0.975 |
| Groundedness, lexical | 0.930 |
| Citation precision | 0.837 |
| Answer fact hit rate (must_include) | 0.978 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.017 |
| Answers that needed a citation repair call | 0.100 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 3.3 / 5.0 |
| Total cost | $0.1218 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1070 |
| `anthropic/claude-haiku-5.5` | $0.0148 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.02 |
| retrieve_dense | 0.18 | 0.23 |
| retrieve_lexical | 0.20 | 0.37 |
| fuse | 0.20 | 0.41 |
| rerank | 0.07 | 0.10 |
| generate | 0.03 | 0.05 |
| verify_citations | 0.07 | 0.16 |
| repair_citations | 0.03 | 0.06 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 18 | n/a | n/a | 1.000 | n/a |
| exception | 8 | 1.000 | 0.938 | 1.000 | 1.000 |
| false-premise | 4 | 1.000 | 0.708 | 1.000 | 0.964 |
| injection | 2 | 1.000 | 1.000 | 1.000 | 0.500 |
| legacy | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 9 | 1.000 | 0.944 | 1.000 | 1.000 |
| multi-hop | 6 | 0.750 | 0.917 | 1.000 | 1.000 |
| numeric | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-hop | 32 | 1.000 | 0.969 | 1.000 | 0.969 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 0.971 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (2)

- `m-alert-to-webhook` - missed evidence (recall@10 < 1): _Can an alert be sent to my own HTTPS endpoint, and how do I verify that a delivery really came from Orbitra?_
- `m-expired-token-who` - missed evidence (recall@10 < 1): _My requests fail with ORB-4012. Who can create a replacement token?_
