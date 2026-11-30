# Load test: simulated, default settings (8 generation slots, pool 10)

- Run `20261130T210149Z-simulated-default-settings-8-generation-slots-pool-10` at 2026-11-30 21:01 UTC, git `d932fbc`
- `POST /v1/query` on http://127.0.0.1:8100, store `postgres` with 100,133 chunks
- Embedding space `fake-hashing` (256 dims)
- 156 distinct questions, Poisson arrivals, seed 7; latency is measured from each request's scheduled send time
- Cost: $0.0000

| Offered rps | Sent | OK | Errors | Throughput | p50 ms | p95 ms | p99 ms | Server p95 ms |
|---|---|---|---|---|---|---|---|---|
| 2 | 40 | 40 | 0 | 2.24 | 1,688 | 2,157 | 2,193 | 2,142 |
| 4 | 80 | 80 | 0 | 3.12 | 1,635 | 2,312 | 2,627 | 2,303 |
| 8 | 160 | 160 | 0 | 7.43 | 1,730 | 2,744 | 3,105 | 2,735 |
| 12 | 240 | 240 | 0 | 9.55 | 4,155 | 5,468 | 5,874 | 5,456 |
| 16 | 320 | 320 | 0 | 9.7 | 6,032 | 11,831 | 12,502 | 11,816 |

Server stage p50 / p95 (ms):

| Offered rps | embed_query | fuse | generate | rerank | retrieve_dense | retrieve_lexical | verify_citations |
|---|---|---|---|---|---|---|---|
| 2 | 401 / 448 | 0 / 0 | 840 / 1,080 | 408 / 773 | 9 / 15 | 45 / 60 | 0 / 0 |
| 4 | 406 / 479 | 0 / 0 | 813 / 1,280 | 422 / 847 | 8 / 14 | 44 / 48 | 0 / 0 |
| 8 | 402 / 448 | 0 / 0 | 791 / 1,459 | 382 / 793 | 7 / 13 | 44 / 48 | 0 / 0 |
| 12 | 399 / 460 | 0 / 1 | 789 / 1,252 | 416 / 817 | 7 / 11 | 44 / 47 | 0 / 0 |
| 16 | 400 / 452 | 0 / 1 | 791 / 1,286 | 385 / 767 | 7 / 10 | 44 / 48 | 0 / 0 |
