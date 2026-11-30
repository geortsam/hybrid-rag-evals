# Load test: simulated Haiku latency, 100k chunks, max_concurrency 64

- Run `20261130T204116Z-simulated-haiku-latency-100k-chunks-max-concurrency-64` at 2026-11-30 20:41 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 8 | 160 | 160 | 0 | 7.34 | 1,648 | 2,261 | 2,654 | 2,240 |
| 16 | 320 | 320 | 0 | 14.43 | 1,613 | 2,214 | 2,455 | 2,196 |
| 24 | 480 | 480 | 0 | 22.01 | 1,601 | 2,217 | 2,468 | 2,202 |
| 32 | 640 | 640 | 0 | 30.16 | 1,617 | 2,248 | 2,684 | 2,236 |
| 48 | 960 | 960 | 0 | 44.97 | 1,608 | 2,247 | 2,573 | 2,232 |
| 64 | 1280 | 1280 | 0 | 58.58 | 1,600 | 2,237 | 2,644 | 2,219 |
| 96 | 1920 | 1920 | 0 | 71.43 | 3,253 | 6,890 | 20,650 | 6,861 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 8 | 401 / 449 | 0 / 0 | 822 / 1,336 | 438 / 782 | 7 / 12 | 84 / 91 | 0 / 0 |
| 16 | 400 / 452 | 0 / 0 | 796 / 1,295 | 399 / 804 | 7 / 10 | 84 / 94 | 0 / 0 |
| 24 | 398 / 451 | 0 / 0 | 764 / 1,215 | 382 / 831 | 7 / 9 | 84 / 93 | 0 / 0 |
| 32 | 398 / 455 | 0 / 0 | 810 / 1,289 | 388 / 839 | 7 / 10 | 86 / 96 | 0 / 0 |
| 48 | 397 / 456 | 0 / 0 | 776 / 1,253 | 383 / 839 | 8 / 14 | 90 / 109 | 0 / 0 |
| 64 | 396 / 451 | 0 / 1 | 766 / 1,266 | 380 / 829 | 9 / 30 | 96 / 127 | 0 / 0 |
| 96 | 395 / 454 | 0 / 1 | 786 / 1,264 | 389 / 820 | 1,354 / 3,357 | 1,433 / 3,422 | 0 / 0 |
