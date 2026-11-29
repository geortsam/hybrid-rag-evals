# Eval report `20261129T185747Z-6cd4a1f2`

- Dataset: **orbitra-golden** v2.1 (91 examples: 61 answerable, 30 unanswerable)
- Models: embedding `openai/text-embedding-3-small`, reranker `http:cohere:cohere/rerank-v3.5`, LLM `anthropic/claude-sonnet-5.5`, judge `google/gemini-3.8-flash`
- Split: `test` - mode: `replay` - groundedness: `llm_judge` - settings fingerprint `6cd4a1f237e9c3d9` - git `1d96e64`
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
| Groundedness (llm_judge) | 0.982 |
| Groundedness, lexical | 0.890 |
| Citation precision | 0.886 |
| Answer fact hit rate (must_include) | 0.984 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.107 |
| Abstention accuracy | 0.989 |
| Abstention precision / recall | 0.968 / 1.000 |
| False abstention rate | 0.016 |
| Latency p50 / p95 (ms) | 3.7 / 5.8 |
| Total cost | $0.4353 |

## Cost by model

| Model | USD |
|---|---|
| `anthropic/claude-sonnet-5.5` | $0.2872 |
| `cohere/rerank-v3.5` | $0.1480 |
| `openai/text-embedding-3-small` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.02 | 0.04 |
| retrieve_dense | 0.19 | 0.28 |
| retrieve_lexical | 0.21 | 0.37 |
| fuse | 0.21 | 0.37 |
| rerank | 0.12 | 0.15 |
| generate | 0.05 | 0.07 |
| verify_citations | 0.07 | 0.22 |
| repair_citations | 0.05 | 0.09 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 1.000 | n/a |
| exception | 15 | 0.967 | 1.000 | 0.933 | 0.946 |
| false-premise | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| injection | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| legacy | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 18 | 1.000 | 0.972 | 1.000 | 1.000 |
| multi-hop | 11 | 0.955 | 1.000 | 1.000 | 0.902 |
| numeric | 3 | 1.000 | 0.778 | 1.000 | 1.000 |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 1.000 | 1.000 | 0.923 | 1.000 |
| single-hop | 40 | 1.000 | 0.958 | 1.000 | 1.000 |
| superseded | 5 | 1.000 | 0.900 | 1.000 | 1.000 |
| table | 3 | 1.000 | 1.000 | 1.000 | 1.000 |

## Failures (1)

- `e-2fa-starter` - abstained on answerable: _Can an Admin on Starter require everyone to use two-factor authentication?_
