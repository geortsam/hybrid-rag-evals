# Performance

How much traffic one API process takes, what limits it, and how to size a deployment. All
numbers come from reports in [`evals/baselines/load/`](../evals/baselines/load), produced
with the `hybrid-rag bench` commands below. Measured on 30 November 2026.

## Results at a glance

| | Requests/s with p95 ≤ 2.3 s | p50 / p95 at that rate | Beyond it |
|---|---|---|---|
| Default settings (8 generation slots, pool 10) | 4 | 1.6 / 2.3 s | Throughput stops at 9.7 rps; p95 11.8 s at 16 rps |
| Tuned for hosted models (128 slots, pool 40) | **96** | 1.6 / 2.2 s | Knee at 100–115 rps; excess is shed fast, the process stays up |
| Real models: Claude Haiku 5.5 via OpenRouter | 0.5 to 4 tested, all succeeded | 2.0–2.1 s / 3.6–5.9 s | Not pushed further, to stay within budget |

The first two rows use stand-in models that wait as long as the real ones did, on real
Postgres with **100,133 chunks**, so they measure everything this service controls. The
third uses real models end to end: the responses reported $0.24 for 125 requests, and the
OpenRouter balance went down by $0.22 for the whole session, ingestion included.

## How it is measured

- **Open loop, from the scheduled time.** Requests arrive at a fixed average rate (Poisson
  arrivals) whether or not earlier ones have finished, and latency runs from each request's
  *scheduled* send time. A closed loop of N clients slows down with the server and hides its
  queueing (coordinated omission); this does not. The rate steps up until errors pass 10% or
  p95 passes 30 s.
- **Over HTTP, with auth on.** The target is a running `hybrid-rag serve` (uvicorn, one
  process), so the measurement includes HTTP parsing, middleware, the API-key lookup in
  Postgres, the generation-slot queue and response serialisation.
- **Server-side stage timings** come back in every response's `trace`, so a slow step can be
  told apart from queueing: when latency grows and no stage does, requests are waiting.
- **Stand-in models with real timing.** `HRAG_FAKE_LATENCY__*` makes the offline fakes sleep
  for a log-normal time fitted to a measured median and p95. The profile used is Claude
  Haiku's measured stage times: query embedding 392 / 449 ms, rerank 382 / 826 ms, generation
  778 / 1,266 ms (median / p95). 96% of requests reach generation, so generation load is
  close to the worst case.
- **A realistic index.** `hybrid-rag bench seed` adds 10,000 synthetic documents (10 chunks
  each) to the golden corpus. Their words follow the real corpus's frequency ranking, so BM25
  posting lists look like a real collection's.
- **A budget guard for real models.** `--max-cost` adds up the cost each response reports and
  stops sending before the cap, counting requests still in flight at the costliest price seen.

```bash
hybrid-rag bench seed --docs 10000 --sections 10           # Postgres; about 2.5 min here
hybrid-rag keys create --name bench --scope query --rate-limit 1000000
HRAG_FAKE_LATENCY__EMBED_MS='[392,449]' HRAG_FAKE_LATENCY__RERANK_MS='[382,826]' \
HRAG_FAKE_LATENCY__GENERATE_MS='[778,1266]' hybrid-rag serve --port 8100   # fake providers
HRAG_BENCH_KEY=... hybrid-rag bench load --url http://127.0.0.1:8100 --rates 16,32,64,96,128 --duration 20
HRAG_BENCH_KEY=... hybrid-rag bench load --url ... --rates 1 --requests 25 --stream --max-cost 0.07
```

The "throughput" column in the reports counts the drain after the last arrival, so it reads
below the offered rate even when the server keeps up. Latency is the signal.

## What limited throughput, in the order it appeared

Each limit hid the next. The fixes for 3 and 4 are now in the code; the others are settings.

1. **Generation slots: 10 rps.** `HRAG_GENERATION__MAX_CONCURRENCY` defaults to 8, to protect
   a local GPU server. With generation taking about 0.8 s, 8 slots serve 8 / 0.8 = 10 requests
   per second, and that is exactly where throughput stopped (9.7 rps) while every stage kept
   its normal speed. With hosted models, raise it.
2. **The database connection pool: about 70 rps.** With 64 slots, latency stayed flat to
   64 rps, then at 96 rps vector search went from 9 ms to 1,354 ms at p50. A 7 ms query does
   not take 1.3 s; requests were waiting for one of the pool's 10 connections. A pool of 40
   removed that wait ([diagnosis](../evals/baselines/load/diagnosis)).
3. **BM25 fetched every matching row: about 82 rps.** pg_search warned that the BM25 query
   could not use its Top‑K scan, because it ordered by `score DESC, chunk_key` and only the
   first column can be pushed into the index. With common words in a question, nearly every
   chunk matches, so each query fetched about 100,000 rows to return 50: 94 ms per query.
   Ordering by the score alone, and breaking ties by key in Python, takes 50 ms, or 15 ms when
   spread over parallel workers. A test now checks that the query plan uses the Top‑K scan.
4. **Parallel workers per query: still about 82 rps.** After the Top‑K fix, searches still
   slowed down at 96 rps ([diagnosis](../evals/baselines/load/diagnosis)). The image sets
   `max_parallel_workers_per_gather = 10`, which helps one large query and hurts many small
   ones: each search fanned out to 11 processes. Turning it off for this service's connections
   (`HRAG_DATABASE__PARALLEL_WORKERS_PER_QUERY`, default 0) made 96 rps clean, with vector
   search at 11 ms and BM25 at 52 ms. Together, fixes 3 and 4 cut database CPU at 96 rps from
   about 12 cores to 4.1. Latency did not suffer: BM25 runs alongside the ~400 ms query
   embedding anyway.
5. **One Python process: about 100–115 rps.** With 1–4 fixed, a single process reached 112 rps
   in its best run, using 0.84–0.86 of a core, which is one event loop near its limit. The
   database used 5.7 of 20 cores. The knee moved between about 100 and 115 rps from run to
   run, so 96 rps is quoted as the rate that passed cleanly every time. More traffic needs
   more API processes.
6. **Overload crashed the process on Windows.** Past about 500 open connections, Windows'
   `select()` fails ("too many file descriptors") and the event loop died, taking the process
   with it. `hybrid-rag serve --limit-concurrency` now sheds load instead: beyond the limit,
   uvicorn answers 503 at once and closes the connection. The default is 200 on Windows and
   no limit elsewhere. In the tuned run at 128 rps (limit 450), 13% of requests were shed,
   most surfacing as connection resets rather than clean 503s, and the process stayed up.

The seeding also found a deployment bug: Docker gives containers 64 MB of `/dev/shm`, and a
parallel HNSW build over 100k chunks needs about 1 GB (`maintenance_work_mem` is 991 MB in
this image), so it failed with "could not resize shared memory segment". `docker-compose.yml`
now sets `shm_size: 2gb` for the database. Without it, the first large index build, for
example at the end of an embedding backfill, would fail in the same way.

## Real models

Claude Haiku 5.5, `text-embedding-3-small` and Cohere Rerank 3.5, all through OpenRouter, on
Postgres with the 32-document golden corpus. 100 requests at 0.5, 1, 2 and 4 rps, then 25
streamed requests at 1 rps. All succeeded.

| Offered rps | p50 | p95 | Embed query p50 / p95 | Rerank p50 / p95 | Generate p50 / p95 | Search (DB) p95 |
|---|---|---|---|---|---|---|
| 0.5 | 2,060 ms | 3,564 ms | 474 / 764 | 420 / 673 | 1,145 / 2,457 | 6 ms |
| 1 | 2,145 ms | 3,988 ms | 473 / 704 | 395 / 1,060 | 1,116 / 1,750 | 6 ms |
| 2 | 2,104 ms | 4,165 ms | 432 / 530 | 401 / 647 | 1,216 / 2,282 | 6 ms |
| 4 | 2,036 ms | 5,907 ms | 430 / 1,102 | 401 / 647 | 1,116 / 2,531 | 6 ms |

- **The network is the latency.** Embedding the query and reranking take about 0.85 s before
  generation starts; Postgres search takes under 10 ms. Each step had 25 requests, so a p95
  rests on one or two of them, and the rise at 4 rps comes from upstream variance in
  generation and embedding, not from this service.
- **Streaming barely helps these answers.** For answered questions, the first verified
  sentence arrived only 15 ms (p50) before the complete answer with Haiku, and about 180 ms
  with the stand-ins: answers on this corpus are one to three sentences, a sentence is released only
  once the next one starts, and 8 of 17 live answers released one early. Streaming pays off
  for long answers. For short ones, the lever is the 0.85 s of network calls in front of
  generation, which a self-hosted embedder and reranker would cut. (The live figures come
  from the server's `query.completed` logs; the report's answered-only column was added
  after that run.)
- The reranker is 90% of the cost: $0.002 of the $0.0022 per question.

## Sizing a deployment

Per API process, with the measured timings above:

| Setting | Rule of thumb | Example: 80 rps per process |
|---|---|---|
| `HRAG_GENERATION__MAX_CONCURRENCY` | peak rps × share that reaches generation × p95 generation time, plus repairs | 80 × 1.0 × 1.3 s ≈ 104 → 128 |
| `HRAG_DATABASE__POOL_MAX_SIZE` | at least peak rps × 0.1 s, then measure | 8 → 20 |
| `HRAG_DATABASE__PARALLEL_WORKERS_PER_QUERY` | 0 for online traffic (the default) | 0 |
| `--limit-concurrency` (Linux) | about 1.5 × peak rps × p95 latency | 1.5 × 80 × 2.3 s ≈ 280 |
| API processes | peak rps ÷ about 80, for headroom below the knee | 200 rps → 3 |
| Postgres `max_connections` | processes × pool + workers + margin | 3 × 20 + 10 → 100 |
| Database `shm_size` | at least `maintenance_work_mem` | 2 GB |

## Caveats

- **One machine:** an Intel Core i7-12700K (12 cores, 20 threads, 32 GB) running Windows 11,
  with Postgres in Docker Desktop (20 CPUs, 16 GB) and the load generator on the same host.
  On Linux, uvicorn would use epoll instead of `select()`, and `uvloop` is usually faster;
  treat the per-process figures as conservative.
- **The stand-in models use little CPU**, while real SDK clients do some work per call, so
  the per-process ceiling with real models may be somewhat lower.
- **The corpus is synthetic filler** around a real one. Real collections have longer,
  more varied documents, which affects BM25 more than the vector index.
- The live run went through OpenRouter; calling providers directly would change the network
  share of latency.
