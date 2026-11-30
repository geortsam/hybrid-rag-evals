# Load test: simulated, tuned for hosted models (128 slots, pool 40, limit 450)

- Run `20261130T210358Z-simulated-tuned-for-hosted-models-128-slots-pool-40-limit-450` at 2026-11-30 21:03 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000
- Stopped early: saturated at 128 rps: 13% errors

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 16 | 320 | 320 | 0 | 14.89 | 1,617 | 2,252 | 2,597 | 2,241 |
| 32 | 640 | 640 | 0 | 29.48 | 1,596 | 2,216 | 2,517 | 2,204 |
| 64 | 1280 | 1280 | 0 | 58.34 | 1,610 | 2,249 | 2,574 | 2,238 |
| 96 | 1920 | 1920 | 0 | 87.26 | 1,627 | 2,240 | 2,605 | 2,220 |
| 128 | 2560 | 2230 | 503: 49, error:ReadError: 281 | 92.63 | 3,259 | 6,066 | 7,584 | 2,306 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 16 | 400 / 451 | 0 / 0 | 777 / 1,256 | 417 / 859 | 7 / 11 | 44 / 49 | 0 / 0 |
| 32 | 398 / 452 | 0 / 0 | 775 / 1,212 | 394 / 816 | 7 / 10 | 45 / 49 | 0 / 0 |
| 64 | 397 / 453 | 0 / 0 | 781 / 1,287 | 388 / 833 | 8 / 14 | 47 / 56 | 0 / 0 |
| 96 | 395 / 453 | 0 / 1 | 780 / 1,291 | 380 / 804 | 11 / 26 | 52 / 73 | 0 / 0 |
| 128 | 401 / 462 | 0 / 1 | 782 / 1,276 | 398 / 841 | 54 / 100 | 86 / 126 | 0 / 0 |
