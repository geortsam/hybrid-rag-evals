# Eval report `20261201T160405Z-b7fa2817`

- Dataset: **orbitra-golden** v2.1 (65 examples: 45 answerable, 20 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-haiku-5.5`, judge `google/gemini-3.8-flash`
- Split: `dev` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `b7fa281710366703` - git `a8dadfb`
- Gate: **PASSED**
- Latency here is in-process time only: every model call was served from the cassette. Measure real latency with a `live` or `record` run.

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.833 |
| Recall@3 | 0.933 |
| Recall@5 | 0.967 |
| Recall@10 | 0.989 |
| MRR | 0.939 |
| Groundedness (llm_judge) | 0.972 |
| Groundedness, lexical | 0.949 |
| Citation precision | 0.824 |
| Answer fact hit rate (must_include) | 0.978 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.117 |
| Abstention accuracy | 1.000 |
| Abstention precision / recall | 1.000 / 1.000 |
| False abstention rate | 0.000 |
| Latency p50 / p95 (ms) | 4.2 / 11.2 |
| Total cost | $0.1706 |

## Cost by model

| Model | USD |
|---|---|
| `cohere/rerank-v3.5` | $0.1530 |
| `anthropic/claude-haiku-5.5` | $0.0176 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.01 | 0.05 |
| retrieve_dense | 0.22 | 0.65 |
| retrieve_lexical | 0.21 | 0.84 |
| fuse | 0.20 | 0.62 |
| rerank | 0.08 | 0.23 |
| decompose | 0.02 | 0.04 |
| generate | 0.03 | 0.04 |
| verify_citations | 0.06 | 0.25 |
| repair_citations | 0.03 | 0.17 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 18 | n/a | n/a | 1.000 | n/a |
| exception | 8 | 1.000 | 0.938 | 1.000 | 1.000 |
| false-premise | 4 | 1.000 | 0.688 | 1.000 | 1.000 |
| injection | 2 | 1.000 | 1.000 | 1.000 | 0.500 |
| legacy | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 9 | 1.000 | 0.944 | 1.000 | 1.000 |
| multi-hop | 6 | 0.750 | 0.917 | 1.000 | 0.958 |
| numeric | 3 | 1.000 | 1.000 | 1.000 | 0.917 |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| single-hop | 32 | 1.000 | 0.969 | 1.000 | 0.969 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (1)

- `m-sso-plan-price` - missed evidence (recall@10 < 1): _Which plan do I need for SAML SSO, and how is that plan priced?_
