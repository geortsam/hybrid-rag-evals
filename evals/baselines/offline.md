# Eval report `20261129T143106Z-5f4188e1`

- Dataset: **orbitra-golden** v1.0 (46 examples: 34 answerable, 12 unanswerable)
- Models: embedding `fake-hashing`, reranker `fake-overlap`, LLM `fake-extractive`
- Split: `all` - mode: `live` - groundedness: `lexical` - settings fingerprint `5f4188e1b9b6366b` - git `e979b75`
- Gate: **PASSED**

## Summary

| Metric | Value |
|---|---|
| Recall@1 | 0.868 |
| Recall@3 | 0.912 |
| Recall@5 | 0.941 |
| Recall@10 | 0.971 |
| MRR | 0.934 |
| Groundedness (lexical) | 1.000 |
| Citation precision | 0.826 |
| Answer fact hit rate (must_include) | 0.647 |
| Forbidden content rate (must_not_include) | n/a |
| Answers that lost an uncited sentence | 0.000 |
| Answers that needed a citation repair call | 0.000 |
| Abstention accuracy | 0.717 |
| Abstention precision / recall | 0.476 / 0.833 |
| False abstention rate | 0.324 |
| Latency p50 / p95 (ms) | 2.8 / 4.1 |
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
| embed_query | 0.07 | 0.10 |
| retrieve_dense | 0.05 | 0.08 |
| retrieve_lexical | 0.04 | 0.06 |
| fuse | 0.12 | 0.13 |
| rerank | 0.28 | 0.31 |
| generate | 0.22 | 0.34 |
| verify_citations | 0.06 | 0.10 |

## By tag

| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |
|---|---|---|---|---|---|
| distractor | 10 | n/a | n/a | 0.800 | 1.000 |
| lexical | 21 | 0.950 | 1.000 | 0.762 | 1.000 |
| multi-hop | 3 | 0.667 | 1.000 | 0.000 | n/a |
| out-of-domain | 2 | n/a | n/a | 1.000 | n/a |
| paraphrase | 14 | 0.929 | 0.839 | 0.500 | 1.000 |
| single-hop | 31 | 0.968 | 0.927 | 0.742 | 1.000 |

## Failures (13)

- `bank-transfer-monthly` - abstained on answerable: _Can I pay for a monthly plan by bank transfer?_
- `error-5031` - abstained on answerable: _How should a client handle ORB-5031?_
- `invitation-expiry` - abstained on answerable: _How long do invitations stay valid?_
- `max-event-size` - abstained on answerable: _What is the largest single event that will be accepted?_
- `multihop-batch-limit` - abstained on answerable: _What is the size limit for one ingestion request, and which error code is returned when it is exceeded?_
- `multihop-expired-token` - abstained on answerable: _My requests fail with ORB-4012. Which role is allowed to create a replacement API token?_
- `multihop-rate-limit` - abstained on answerable: _When my token exceeds the rate limit, which HTTP status and Orbitra error code do I get?_
- `no-error-4044` - answered unanswerable: _What does error ORB-4044 mean?_
- `no-starter-audit-logs` - answered unanswerable: _How long are audit logs retained on the Starter plan?_
- `ownership-transfer` - abstained on answerable: _How is workspace ownership transferred?_
- `refund-destination` - abstained on answerable: _Where does refunded money go, and how long does it take to arrive?_
- `region-change` - abstained on answerable: _Can I move my workspace to a different region later on?_
- `support-response-pro` - abstained on answerable: _How quickly does support respond to Pro customers?_
