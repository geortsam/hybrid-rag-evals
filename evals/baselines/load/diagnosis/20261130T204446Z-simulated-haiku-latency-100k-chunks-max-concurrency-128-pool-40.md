# Load test: simulated Haiku latency, 100k chunks, max_concurrency 128, pool 40

- Run `20261130T204446Z-simulated-haiku-latency-100k-chunks-max-concurrency-128-pool-40` at 2026-11-30 20:44 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000
- Stopped early: saturated at 192 rps: 77% errors

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 64 | 1280 | 1280 | 0 | 58.55 | 1,605 | 2,252 | 2,540 | 2,236 |
| 96 | 1920 | 1920 | 0 | 81.58 | 3,878 | 5,903 | 7,101 | 2,832 |
| 128 | 2560 | 2560 | 0 | 82 | 8,668 | 10,642 | 11,134 | 2,464 |
| 160 | 3200 | 3200 | 0 | 82.5 | 13,471 | 17,810 | 18,352 | 2,674 |
| 192 | 3840 | 868 | error:ConnectError: 828, timeout: 2144 | 6.34 | 7,798 | 13,230 | 15,658 | 2,414 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 64 | 397 / 454 | 0 / 1 | 788 / 1,265 | 381 / 815 | 9 / 20 | 96 / 129 | 0 / 0 |
| 96 | 406 / 466 | 0 / 1 | 793 / 1,300 | 388 / 850 | 86 / 863 | 189 / 915 | 0 / 0 |
| 128 | 407 / 468 | 0 / 1 | 800 / 1,287 | 396 / 816 | 83 / 569 | 181 / 531 | 0 / 0 |
| 160 | 406 / 468 | 0 / 1 | 794 / 1,286 | 393 / 837 | 84 / 938 | 180 / 808 | 0 / 0 |
| 192 | 411 / 474 | 0 / 1 | 793 / 1,292 | 397 / 863 | 95 / 203 | 184 / 338 | 0 / 0 |
