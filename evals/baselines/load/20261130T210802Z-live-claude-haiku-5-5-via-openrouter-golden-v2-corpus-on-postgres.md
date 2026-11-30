# Load test: live: Claude Haiku 5.5 via OpenRouter, golden v2 corpus on Postgres

- Run `20261130T210802Z-live-claude-haiku-5-5-via-openrouter-golden-v2-corpus-on-postgres` at 2026-11-30 21:08 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8200, store `postgres` with 133 chunks
- Embedding space `openai/text-embedding-3-small` (1536 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.1910 of a $0.23 cap

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 25 | 25 | 0 | 0.53 | 2,060 | 3,564 | 7,005 | 3,546 |
| 1 | 25 | 25 | 0 | 1.18 | 2,144 | 3,988 | 5,273 | 3,970 |
| 2 | 25 | 25 | 0 | 1.59 | 2,104 | 4,165 | 5,596 | 4,144 |
| 4 | 25 | 25 | 0 | 2.02 | 2,036 | 5,907 | 7,342 | 5,896 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | repair_citations | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 474 / 764 | 0 / 0 | 1,145 / 2,457 | 1,382 / 3,408 | 420 / 673 | 4 / 5 | 4 / 6 | 0 / 0 |
| 1 | 473 / 704 | 0 / 0 | 1,116 / 1,750 | 1,567 / 2,329 | 395 / 1,060 | 4 / 6 | 3 / 4 | 0 / 0 |
| 2 | 432 / 530 | 0 / 0 | 1,216 / 2,282 | 1,886 / 2,620 | 401 / 647 | 4 / 6 | 3 / 4 | 0 / 0 |
| 4 | 430 / 1,102 | 0 / 0 | 1,116 / 2,531 | 2,895 / 3,058 | 401 / 647 | 4 / 6 | 3 / 5 | 0 / 1 |
