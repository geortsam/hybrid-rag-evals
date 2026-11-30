# Load test: simulated, tuned, streaming

- Run `20261130T211127Z-simulated-tuned-streaming` at 2026-11-30 21:11 UTC, git `d932fbc`
- `POST /v1/query/stream` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms | Answered p50 / p95 ms | First sentence p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 320 | 320 | 0 | 14.43 | 1,748 | 2,276 | 2,674 | 2,265 | 1,769 / 2,282 | 1,584 / 2,155 |
| 64 | 1280 | 1280 | 0 | 57.92 | 1,662 | 2,261 | 2,591 | 2,245 | 1,697 / 2,306 | 1,530 / 2,205 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 16 | 398 / 452 | 0 / 1 | 901 / 1,321 | 415 / 850 | 7 / 11 | 44 / 53 | 0 / 0 |
| 64 | 396 / 454 | 0 / 0 | 836 / 1,303 | 390 / 829 | 9 / 17 | 48 / 58 | 0 / 0 |
