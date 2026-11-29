# Eval report `20261129T143105Z-5f4188e1`

- Dataset: **orbitra-golden** v2.0 (89 examples: 59 answerable, 30 unanswerable)
- Models: embedding `fake-hashing`, reranker `fake-overlap`, LLM `fake-extractive`
- Split: `test` - mode: `live` - groundedness: `lexical` - settings fingerprint `5f4188e1b9b6366b` - git `e979b75`
- Gate: **PASSED**

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.686 |
| Recall@3 | 0.890 |
| Recall@5 | 0.949 |
| Recall@10 | 1.000 |
| MRR | 0.848 |
| Groundedness (lexical) | 1.000 |
| Citation precision | 0.779 |
| Answer fact hit rate (must_include) | 0.483 |
| Forbidden content rate (must_not_include) | 0.000 |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.000 |
| Abstention accuracy | 0.607 |
| Abstention precision / recall | 0.444 / 0.667 |
| False abstention rate | 0.424 |
| Latency p50 / p95 (ms) | 3.3 / 5.0 |
| Total cost | $0.0000 |

## Cost by model

| Model | USD |
|---|---|
| `fake-hashing` | $0.0000 |
| `fake-overlap` | $0.0000 |
| `fake-extractive` | $0.0000 |

## Latency by stage (ms)

| Stage | p50 | p95 |
|---|---|---|
| embed_query | 0.07 | 0.09 |
| retrieve_dense | 0.10 | 0.14 |
| retrieve_lexical | 0.10 | 0.18 |
| fuse | 0.20 | 0.31 |
| rerank | 0.27 | 0.33 |
| generate | 0.20 | 0.30 |
| verify_citations | 0.06 | 0.10 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 27 | n/a | n/a | 0.630 | 1.000 |
| exception | 14 | 1.000 | 0.911 | 0.500 | 1.000 |
| false-premise | 4 | 1.000 | 0.708 | 0.500 | 1.000 |
| injection | 1 | 1.000 | 0.333 | 1.000 | 1.000 |
| legacy | 2 | 1.000 | 0.350 | 1.000 | 1.000 |
| lexical | 18 | 0.917 | 0.778 | 0.889 | 1.000 |
| multi-hop | 11 | 0.909 | 0.955 | 0.182 | 1.000 |
| numeric | 3 | 1.000 | 0.611 | 0.000 | n/a |
| out-of-domain | 3 | n/a | n/a | 1.000 | n/a |
| paraphrase | 13 | 0.923 | 0.894 | 0.538 | 1.000 |
| single-hop | 40 | 0.950 | 0.834 | 0.675 | 1.000 |
| superseded | 5 | 1.000 | 0.640 | 0.600 | 1.000 |
| table | 3 | 1.000 | 1.000 | 0.667 | 1.000 |

## Failures (35)

- `b-bank-transfer` - abstained on answerable: _Can I pay for a monthly plan by bank transfer?_
- `b-cancel-notice` - abstained on answerable: _How much notice is needed to stop an annual contract from renewing?_
- `b-refund-condition` - abstained on answerable: _Under what usage condition is a monthly charge refundable?_
- `e-ai-insights-frankfurt` - abstained on answerable: _Can a workspace hosted in Frankfurt use AI Insights?_
- `e-paused-cdc` - abstained on answerable: _What happens if a PostgreSQL CDC source stays paused for more than three days?_
- `e-ruby-sdk-support` - abstained on answerable: _Will Orbitra support help me with a bug in the Ruby SDK?_
- `f-bug-bounty` - abstained on answerable: _How much does Orbitra's bug bounty programme pay for a critical vulnerability?_
- `f-pro-sso` - abstained on answerable: _How do I turn on SAML SSO for my Pro workspace?_
- `l-certifications` - abstained on answerable: _Which security certifications does Orbitra hold?_
- `l-oql-timeout` - abstained on answerable: _How long can an OQL query run on Enterprise before it times out?_
- `l-polling` - abstained on answerable: _How often are S3 and GCS sources checked for new files?_
- `l-timestamps` - abstained on answerable: _How old can an event's timestamp be and still be accepted?_
- `l-webhook-replay` - abstained on answerable: _How old can a webhook timestamp be before I should reject the delivery?_
- `l-workspace-grace` - abstained on answerable: _How long can a deleted workspace still be restored?_
- `m-annual-bank-discount` - abstained on answerable: _If I move Pro to annual billing, can I then pay by bank transfer, and what discount do I get?_
- ... and 20 more
