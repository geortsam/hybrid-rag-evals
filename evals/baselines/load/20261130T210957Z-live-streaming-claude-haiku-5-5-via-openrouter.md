# Load test: live streaming: Claude Haiku 5.5 via OpenRouter

- Run `20261130T210957Z-live-streaming-claude-haiku-5-5-via-openrouter` at 2026-11-30 21:09 UTC, git `d932fbc`
- `POST /v1/query/stream` on http://127.0.0.1:8200, store `postgres` with 133 chunks
- Embedding space `openai/text-embedding-3-small` (1536 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0488 of a $0.07 cap

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms | First sentence p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 25 | 25 | 0 | 0.9 | 2,049 | 3,756 | 7,262 | 3,741 | 2,118 / 3,847 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | repair_citations | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|---|
| 1 | 448 / 1,253 | 0 / 0 | 990 / 2,350 | 1,614 / 3,444 | 397 / 895 | 4 / 5 | 3 / 5 | 0 / 0 |
