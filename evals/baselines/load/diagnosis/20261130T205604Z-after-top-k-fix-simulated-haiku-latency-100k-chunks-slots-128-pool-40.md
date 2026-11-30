# Load test: after Top-K fix: simulated Haiku latency, 100k chunks, slots 128, pool 40

- Run `20261130T205604Z-after-top-k-fix-simulated-haiku-latency-100k-chunks-slots-128-pool-40` at 2026-11-30 20:56 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000
- Stopped early: saturated at 128 rps: 21% errors

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 64 | 1280 | 1280 | 0 | 58.38 | 1,646 | 2,257 | 2,650 | 2,230 |
| 96 | 1920 | 1920 | 0 | 81.97 | 2,419 | 3,573 | 3,973 | 2,433 |
| 128 | 2560 | 2013 | 503: 543, error:ReadError: 4 | 80.35 | 4,840 | 5,663 | 6,134 | 2,710 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 64 | 397 / 454 | 0 / 1 | 784 / 1,272 | 387 / 835 | 17 / 48 | 49 / 138 | 0 / 0 |
| 96 | 409 / 468 | 0 / 1 | 786 / 1,295 | 398 / 850 | 114 / 341 | 178 / 392 | 0 / 0 |
| 128 | 409 / 468 | 0 / 1 | 805 / 1,276 | 394 / 828 | 139 / 841 | 200 / 739 | 0 / 0 |
