"""Command line: db, ingest, search, serve, worker, jobs, keys, embeddings, vectors and eval."""

import asyncio
import contextlib
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, TypeVar, cast

import typer
from pydantic import TypeAdapter, ValidationError

from hybrid_rag import _async
from hybrid_rag.auth.keys import SCOPES, ApiKeyRecord, Scope, generate_key
from hybrid_rag.auth.store import PostgresKeyStore
from hybrid_rag.config import Settings
from hybrid_rag.domain.models import DEFAULT_TENANT, EmbeddingSpace, RetrievalQuery, TenantId
from hybrid_rag.factory import build_reranker, build_retriever, build_space_router, build_store
from hybrid_rag.ingestion.loaders import load_paths
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.jobs.queue import STATUSES, IngestJob, JobStatus, PostgresJobQueue
from hybrid_rag.observability.cost import PriceTable
from hybrid_rag.observability.timing import TraceRecorder
from hybrid_rag.spaces import switch
from hybrid_rag.spaces.router import NoEmbedderError, SpaceRouter
from hybrid_rag.storage.base import ChunkStore, SpaceError

_T = TypeVar("_T")

app = typer.Typer(no_args_is_help=True, add_completion=False)
db_app = typer.Typer(no_args_is_help=True)
app.add_typer(db_app, name="db", help="Database administration.")
eval_app = typer.Typer(no_args_is_help=True)
app.add_typer(eval_app, name="eval", help="Evaluation harness.")
keys_app = typer.Typer(no_args_is_help=True)
jobs_app = typer.Typer(no_args_is_help=True)
app.add_typer(jobs_app, name="jobs", help="Ingest jobs (stored in Postgres).")
app.add_typer(keys_app, name="keys", help="API keys (stored in Postgres).")
embeddings_app = typer.Typer(no_args_is_help=True)
app.add_typer(
    embeddings_app,
    name="embeddings",
    help="Embedding spaces: switch embedding models without downtime (Postgres).",
)
vectors_app = typer.Typer(no_args_is_help=True)
app.add_typer(
    vectors_app,
    name="vectors",
    help="Passage vectors made ahead of time, for a process that ingests a fixed corpus at "
    "startup.",
)
bench_app = typer.Typer(no_args_is_help=True)
app.add_typer(bench_app, name="bench", help="Load testing: seed a large corpus, measure latency.")


@eval_app.command("run")
def eval_run(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", exists=True, dir_okay=False)
    ] = None,
    out: Annotated[Path, typer.Option(file_okay=False)] = Path("evals/reports"),
    mode: Annotated[str | None, typer.Option(help="live | record | replay")] = None,
    cassette: Annotated[Path | None, typer.Option()] = None,
    split: Annotated[str | None, typer.Option(help="dev | test | all (default: config)")] = None,
    set_: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Override a setting for this run, e.g. --set "
            "generation.include_community_sources=true (repeatable; values are YAML).",
        ),
    ] = None,
    use_configured_store: Annotated[
        bool,
        typer.Option(help="Evaluate against HRAG_STORE__BACKEND (use a dedicated database)."),
    ] = False,
    fail_on_gate: Annotated[bool, typer.Option()] = True,
) -> None:
    """Run the golden dataset through the full pipeline; write JSON + Markdown reports."""
    from hybrid_rag.evals.config_file import load_eval_config
    from hybrid_rag.evals.dataset import load_dataset
    from hybrid_rag.evals.report import render_markdown
    from hybrid_rag.evals.runner import run_eval

    if mode not in (None, "live", "record", "replay"):
        raise typer.BadParameter("mode must be live, record or replay")
    if split not in (None, "dev", "test", "all"):
        raise typer.BadParameter("split must be dev, test or all")
    from hybrid_rag.evals.config_file import parse_overrides

    try:
        overrides = parse_overrides(set_ or [])
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    resolved = load_eval_config(
        config,
        overrides,
        mode=mode,
        cassette_path=str(cassette) if cassette else None,
        split=split,
    )
    corpus = load_dataset(dataset)

    async def run() -> object:
        store = await build_store(resolved.settings) if use_configured_store else None
        try:
            return await run_eval(
                corpus, resolved.settings, resolved.eval, resolved.gate, store=store
            )
        finally:
            if store is not None:
                await store.close()

    from hybrid_rag.evals.schemas import EvalReport

    report = _async.run(run())
    assert isinstance(report, EvalReport)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / report.run_id
    stem.with_suffix(".json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    markdown = render_markdown(report)
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    typer.echo(markdown)
    typer.echo(f"wrote {stem}.json and {stem}.md")
    if fail_on_gate and not report.summary.gate_passed:
        raise typer.Exit(code=1)


@eval_app.command("calibrate")
def eval_calibrate(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", exists=True, dir_okay=False)
    ] = None,
    mode: Annotated[str | None, typer.Option(help="live | record | replay")] = None,
    split: Annotated[
        str | None, typer.Option(help="dev | test | all (default: dev if the dataset has one)")
    ] = None,
) -> None:
    """Sweep the abstention threshold (one run with the gate disabled) and recommend one.

    Calibrate on dev and report on test: a threshold tuned on the reported examples looks
    better than it will be in production.
    """
    from hybrid_rag.evals.config_file import load_eval_config
    from hybrid_rag.evals.dataset import load_dataset
    from hybrid_rag.evals.report import calibrate, render_calibration
    from hybrid_rag.evals.runner import run_eval

    corpus = load_dataset(dataset)
    if split is None:
        split = "dev" if any(e.split == "dev" for e in corpus.dataset.examples) else "all"
    resolved = load_eval_config(config, mode=mode, split=split)
    # Calibration only needs abstention outcomes; judging groundedness here would be spend.
    cal_eval = resolved.eval.model_copy(update={"groundedness": "lexical"})
    s = resolved.settings
    ungated = s.model_copy(
        update={"abstention": s.abstention.model_copy(update={"min_rerank_score": 0.0})}
    )
    typer.echo(f"calibrating on split: {split}", err=True)
    report = _async.run(run_eval(corpus, ungated, cal_eval, resolved.gate))
    typer.echo(render_calibration(calibrate(report)))


@eval_app.command("judge-check")
def eval_judge_check(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", exists=True, dir_okay=False)
    ] = None,
    mode: Annotated[str | None, typer.Option(help="live | record | replay")] = None,
    out: Annotated[Path, typer.Option(file_okay=False)] = Path("evals/reports"),
) -> None:
    """Score the configured judge (and the lexical scorer) against hand-labelled claims."""
    from hybrid_rag.evals.config_file import load_eval_config
    from hybrid_rag.evals.judge_check import load_judge_set, render_judge_check, run_judge_check
    from hybrid_rag.evals.runner import build_providers

    resolved = load_eval_config(config, mode=mode)
    cfg = resolved.eval.model_copy(update={"groundedness": "llm_judge"})
    data, passages = load_judge_set(dataset)

    async def run() -> object:
        providers = build_providers(resolved.settings, cfg)
        try:
            assert providers.judge is not None
            return await run_judge_check(
                data,
                passages,
                providers.judge,
                lexical_threshold=cfg.support_threshold,
                concurrency=cfg.concurrency,
            )
        finally:
            if providers.cassette is not None:
                providers.cassette.save()
            await providers.aclose()

    from hybrid_rag.evals.judge_check import JudgeCheckReport

    report = _async.run(run())
    assert isinstance(report, JudgeCheckReport)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / report.run_id
    stem.with_suffix(".json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    markdown = render_judge_check(report)
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    typer.echo(markdown)


@eval_app.command("compare")
def eval_compare(
    base: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    head: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
) -> None:
    """Metric deltas between two JSON reports."""
    from hybrid_rag.evals.report import compare_markdown
    from hybrid_rag.evals.schemas import EvalReport

    a = EvalReport.model_validate_json(base.read_text(encoding="utf-8"))
    b = EvalReport.model_validate_json(head.read_text(encoding="utf-8"))
    if a.settings_fingerprint == b.settings_fingerprint and a.dataset_version == b.dataset_version:
        typer.echo("note: identical settings and dataset - deltas reflect code changes only")
    typer.echo(compare_markdown(a, b))


def _scopes(values: list[str]) -> tuple[Scope, ...]:
    bad = sorted(set(values) - set(SCOPES))
    if bad or not values:
        raise typer.BadParameter(f"scopes must be some of {', '.join(SCOPES)}")
    return tuple(cast("Scope", v) for v in values)


def _key_json(record: ApiKeyRecord) -> str:
    return record.model_dump_json(exclude={"key_sha256"})


_TENANT = TypeAdapter(TenantId)


def _tenant(value: str) -> str:
    try:
        return _TENANT.validate_python(value)
    except ValidationError:
        raise typer.BadParameter(
            "a tenant is 1-63 lowercase letters, digits, '-' or '_', starting with a letter "
            "or digit"
        ) from None


TenantOption = Annotated[
    str,
    typer.Option(
        callback=_tenant,
        help="Whose documents: each key, document and job belongs to one tenant.",
    ),
]


async def _key_store() -> PostgresKeyStore:
    s = Settings()
    if s.store.backend != "postgres":
        typer.secho(
            "keys are stored in Postgres: set HRAG_STORE__BACKEND=postgres "
            "(or use `hybrid-rag keys static` for a key configured by hash)",
            err=True,
            fg="red",
        )
        raise typer.Exit(code=2)
    return await PostgresKeyStore.connect(s.database.url, max_size=1)


@keys_app.command("create")
def keys_create(
    name: Annotated[str, typer.Option(help="Who or what uses the key, e.g. ci-ingest.")],
    scope: Annotated[list[str], typer.Option(help="query | ingest | admin (repeatable)")],
    rate_limit: Annotated[
        int | None, typer.Option(min=1, help="Requests per minute (default: server)")
    ] = None,
    tenant: TenantOption = DEFAULT_TENANT,
) -> None:
    """Create a key. The key is printed once; only its hash is stored."""
    new = generate_key(name, _scopes(scope), rate_limit_per_minute=rate_limit, tenant=tenant)

    async def run() -> None:
        store = await _key_store()
        try:
            await store.create(new.record)
        finally:
            await store.close()

    _async.run(run())
    typer.echo(json.dumps({"key": new.key, **json.loads(_key_json(new.record))}))
    typer.secho("store the key now: it cannot be shown again", err=True, fg="yellow")


@keys_app.command("list")
def keys_list() -> None:
    """List keys (never the keys themselves): one JSON object per line."""

    async def run() -> list[ApiKeyRecord]:
        store = await _key_store()
        try:
            return await store.list()
        finally:
            await store.close()

    for record in _async.run(run()):
        typer.echo(_key_json(record))


@keys_app.command("revoke")
def keys_revoke(
    key: Annotated[str, typer.Argument(help="The key_id or the 8-character prefix.")],
) -> None:
    """Revoke a key immediately. Revoked keys stay listed for audit."""

    async def run() -> ApiKeyRecord | None:
        store = await _key_store()
        try:
            return await store.revoke(key)
        finally:
            await store.close()

    record = _async.run(run())
    if record is None:
        typer.secho(f"no key matches {key!r}", err=True, fg="red")
        raise typer.Exit(code=1)
    typer.echo(_key_json(record))


@keys_app.command("static")
def keys_static(
    name: Annotated[str, typer.Option()],
    scope: Annotated[list[str], typer.Option(help="query | ingest | admin (repeatable)")],
    rate_limit: Annotated[int | None, typer.Option(min=1)] = None,
    tenant: TenantOption = DEFAULT_TENANT,
) -> None:
    """Generate a key for HRAG_AUTH__STATIC_KEYS (no database needed). Prints the key once
    and the settings entry, which holds only its hash."""
    new = generate_key(name, _scopes(scope), rate_limit_per_minute=rate_limit, tenant=tenant)
    entry = {
        "name": new.record.name,
        "prefix": new.record.prefix,
        "key_sha256": new.record.key_sha256,
        "scopes": list(new.record.scopes),
        **({"rate_limit_per_minute": rate_limit} if rate_limit else {}),
        **({"tenant": tenant} if tenant != DEFAULT_TENANT else {}),
    }
    typer.echo(json.dumps({"key": new.key, "static_key": entry}))
    typer.secho(
        "add static_key to the HRAG_AUTH__STATIC_KEYS JSON list; store the key now",
        err=True,
        fg="yellow",
    )


def _job_json(job: IngestJob) -> str:
    view = {
        "job_id": job.job_id,
        "status": job.status,
        "tenant": job.tenant,
        "priority": job.priority,
        "documents": len(job.documents),
        "processed": job.processed,
        "attempts": f"{job.attempts}/{job.max_attempts}",
        "last_error": job.last_error,
        "submitted_by": job.submitted_by,
        "created_at": job.created_at.isoformat(),
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }
    return json.dumps(view)


def _postgres_settings(what: str) -> Settings:
    s = Settings()
    if s.store.backend != "postgres":
        typer.secho(
            f"{what} needs the shared Postgres queue: set HRAG_STORE__BACKEND=postgres. "
            "With the in-memory store, the API process runs its own worker.",
            err=True,
            fg="red",
        )
        raise typer.Exit(code=2)
    return s


@app.command()
def worker(
    once: Annotated[bool, typer.Option(help="Process at most one job, then exit.")] = False,
) -> None:
    """Drain the ingest queue until interrupted (run as many as you like: SKIP LOCKED)."""
    import signal

    from hybrid_rag.api.container import Container
    from hybrid_rag.observability.logging import configure_logging

    s = _postgres_settings("the worker")
    configure_logging(s.log_level, json=s.log_json)

    async def run() -> None:
        container = await Container.build(s)
        try:
            w = container.worker()
            if once:
                job = await w.run_once()
                typer.echo(_job_json(job) if job else json.dumps({"job": None}))
                return
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError, ValueError):  # Windows
                    loop.add_signal_handler(sig, stop.set)
            await w.run(stop)
        finally:
            await container.aclose()

    with contextlib.suppress(KeyboardInterrupt):
        _async.run(run())


async def _with_queue(fn: Callable[[PostgresJobQueue], Awaitable[_T]]) -> _T:
    s = _postgres_settings("jobs commands")
    queue = await PostgresJobQueue.connect(s.database.url, max_size=1)
    try:
        return await fn(queue)
    finally:
        await queue.close()


@jobs_app.command("list")
def jobs_list(
    status: Annotated[
        str | None, typer.Option(help="queued | running | succeeded | failed")
    ] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 50,
    tenant: Annotated[
        str | None,
        typer.Option(callback=lambda v: v and _tenant(v), help="Only this tenant's jobs."),
    ] = None,
) -> None:
    """Recent jobs of every tenant, newest first. ``--status failed`` is the dead-letter list."""
    if status not in (None, *STATUSES):
        raise typer.BadParameter(f"status must be one of {', '.join(STATUSES)}")
    chosen: JobStatus | None = status  # narrowed by the check above
    for job in _async.run(_with_queue(lambda q: q.list(chosen, limit, tenant=tenant))):
        typer.echo(_job_json(job))


@jobs_app.command("show")
def jobs_show(job_id: str) -> None:
    """One job, with its per-document outcomes."""
    job = _async.run(_with_queue(lambda q: q.get(job_id)))
    if job is None:
        typer.secho(f"no job {job_id!r}", err=True, fg="red")
        raise typer.Exit(code=1)
    typer.echo(job.model_dump_json(indent=2, exclude={"documents"}))


@jobs_app.command("retry")
def jobs_retry(job_id: str) -> None:
    """Re-queue a failed job now, with a fresh set of attempts."""
    job = _async.run(_with_queue(lambda q: q.retry(job_id)))
    if job is None:
        typer.secho(f"no failed job {job_id!r}", err=True, fg="red")
        raise typer.Exit(code=1)
    typer.echo(_job_json(job))


@db_app.command("migrate")
def db_migrate(
    migrations_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "migrations"
    ),
) -> None:
    """Apply pending SQL migrations to HRAG_DATABASE__URL."""
    from hybrid_rag.storage.migrations import migrate

    s = Settings()
    applied = _async.run(
        migrate(
            s.database.url,
            migrations_dir,
            embedding_model=s.embedding.model,
            embedding_dim=s.embedding.dimensions,
            document_prefix=s.embedding.document_prefix,
            query_prefix=s.embedding.query_prefix,
        )
    )
    typer.echo(json.dumps({"applied": applied}))


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(exists=True)],
    tenant: TenantOption = DEFAULT_TENANT,
) -> None:
    """Ingest files/directories (.md, .txt, .rst, .pdf). Idempotent per document."""
    s = Settings()
    if s.store.backend == "memory":
        typer.secho(
            "warning: memory backend - ingested data is lost on exit", err=True, fg="yellow"
        )

    async def run() -> None:
        store = await build_store(s)
        router = build_space_router(s, store)
        try:
            pipeline = IngestionPipeline(store, router, s.chunking)
            for outcome in await pipeline.ingest(load_paths(paths), tenant=tenant):
                typer.echo(outcome.model_dump_json())
        finally:
            await _close_router(router)
            await store.close()

    _async.run(run())


@app.command()
def search(
    question: str,
    top_n: Annotated[int, typer.Option(min=1, max=50)] = 5,
    tenant: TenantOption = DEFAULT_TENANT,
) -> None:
    """Run hybrid retrieval only (no generation) and print scored candidates as JSON."""
    s = Settings()

    async def run() -> None:
        store = await build_store(s)
        router = build_space_router(s, store)
        try:
            retriever = build_retriever(s, store, router, build_reranker(s.reranker))
            trace = TraceRecorder()
            query = RetrievalQuery(text=question, top_n=top_n, tenant=tenant)
            result = await retriever.retrieve(query, trace)
            typer.echo(
                json.dumps(
                    {
                        "result": result.model_dump(mode="json"),
                        "timings": [t.model_dump(mode="json") for t in trace.timings],
                    },
                    indent=2,
                )
            )
        finally:
            await _close_router(router)
            await store.close()

    _async.run(run())


# select() on Windows handles at most 512 sockets, and the event loop dies past that. Each
# request in flight holds about two (the client's, and one to a model provider), and the
# database pool needs some too, so shed load well before.
WINDOWS_CONCURRENCY_LIMIT = 200


def serve_concurrency_limit(requested: int | None, platform: str) -> int | None:
    if requested is not None:
        return requested
    return WINDOWS_CONCURRENCY_LIMIT if platform == "win32" else None


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    ingest: Annotated[
        list[Path] | None,
        typer.Option(
            "--ingest",
            exists=True,
            help="Ingest these files or directories before serving (repeatable). For demos on "
            "the in-memory store, which starts empty.",
        ),
    ] = None,
    limit_concurrency: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Answer 503 at once beyond this many concurrent connections (load shedding). "
            f"Default: no limit, except {WINDOWS_CONCURRENCY_LIMIT} on Windows, whose "
            "selector event loop crashes past 512 sockets.",
        ),
    ] = None,
) -> None:
    """Run the API with uvicorn on a psycopg-compatible event loop (works on Windows)."""
    import uvicorn

    from hybrid_rag.api.app import create_app

    limit = serve_concurrency_limit(limit_concurrency, sys.platform)
    app_ = create_app(preload=ingest or ())
    config = uvicorn.Config(
        app_, host=host, port=port, log_level="warning", limit_concurrency=limit
    )
    _async.run(uvicorn.Server(config).serve())


# ------------------------------------------------------------------ embeddings ---


async def _close_router(router: SpaceRouter) -> None:
    for entry in router.embedders:
        closer = getattr(entry.embedder, "aclose", None)
        if closer is not None:
            await closer()


async def _with_spaces(
    what: str, fn: Callable[[ChunkStore, SpaceRouter, Settings], Awaitable[_T]]
) -> _T:
    s = _postgres_settings(what)
    store = await build_store(s)
    router = build_space_router(s, store)
    try:
        return await fn(store, router, s)
    except (SpaceError, NoEmbedderError) as exc:
        typer.secho(str(exc), err=True, fg="red")
        raise typer.Exit(code=1) from exc
    finally:
        await _close_router(router)
        await store.close()


def _space_json(space: EmbeddingSpace, **extra: object) -> dict[str, object]:
    return {**space.model_dump(mode="json"), **extra}


@vectors_app.command("build")
def vectors_build(
    paths: Annotated[list[Path], typer.Argument(exists=True)],
    out: Annotated[Path, typer.Option("--out", "-o", help="The vector file to write.")],
) -> None:
    """Embed a corpus with the configured model and chunking, and save every passage's vector
    for HRAG_EMBEDDING__VECTOR_FILE. Vectors already in OUT are reused rather than paid for
    again, and ones no passage needs any more are dropped."""
    from hybrid_rag.factory import build_embedder
    from hybrid_rag.providers.vector_file import (
        PrecomputedEmbedder,
        VectorFileError,
        load_vectors,
        save_vectors,
    )
    from hybrid_rag.storage.memory import InMemoryChunkStore

    s = Settings()
    spec = s.embedding.model_copy(update={"vector_file": None})
    model, dims, prefix = spec.model, spec.dimensions, spec.document_prefix
    known: dict[str, list[float]] = {}
    if out.is_file():
        try:
            known = load_vectors(out, model=model, dimensions=dims, document_prefix=prefix)
        except VectorFileError as exc:
            typer.secho(f"not reusing {out}: {exc}", err=True, fg="yellow")

    async def run() -> PrecomputedEmbedder:
        recorder = PrecomputedEmbedder(build_embedder(spec), known, record=True)
        try:
            pipeline = IngestionPipeline(InMemoryChunkStore(), recorder, s.chunking)
            await pipeline.ingest(load_paths(paths))
        finally:
            await recorder.aclose()
        return recorder

    recorder = _async.run(run())
    vectors = {k: recorder.vectors[k] for k in recorder.seen}
    save_vectors(out, vectors, model=model, dimensions=dims, document_prefix=prefix)
    typer.echo(
        json.dumps(
            {
                "out": str(out),
                "passages": len(recorder.seen),
                "embedded": recorder.misses,
                "reused": recorder.hits,
                "dropped": len(set(known) - recorder.seen),
                "bytes": out.stat().st_size,
                "model": model,
                "dimensions": dims,
            }
        )
    )


@embeddings_app.command("status")
def embeddings_status() -> None:
    """Every embedding space: state, model, coverage, index, and whether this config can embed
    for it."""

    async def run(store: ChunkStore, router: SpaceRouter, _: Settings) -> None:
        for space in await store.list_spaces():
            status = await store.space_status(space.space_id)
            typer.echo(
                json.dumps(
                    _space_json(
                        space,
                        chunks=status.chunks,
                        missing=status.missing,
                        index_ready=status.index_ready,
                        embedder_configured=router.embedder_for(space) is not None,
                    )
                )
            )

    _async.run(_with_spaces("embeddings commands", run))


@embeddings_app.command("create")
def embeddings_create() -> None:
    """Register the HRAG_EMBEDDING_NEXT__* model as a new space. Writes start filling it now."""

    async def run(store: ChunkStore, router: SpaceRouter, s: Settings) -> None:
        if s.embedding_next is None:
            typer.secho(
                "set HRAG_EMBEDDING_NEXT__* (kind, model, dimensions, base_url, prefixes) to the "
                "new model first; every API replica and worker needs it too",
                err=True,
                fg="red",
            )
            raise typer.Exit(code=2)
        nxt = router.embedders[-1]
        if len(router.embedders) < 2:
            raise SpaceError("HRAG_EMBEDDING_NEXT__* describes the same space as HRAG_EMBEDDING__*")
        space = await switch.create(store, nxt.spec)
        typer.echo(json.dumps(_space_json(space, next="hybrid-rag embeddings backfill")))

    _async.run(_with_spaces("embeddings commands", run))


@embeddings_app.command("backfill")
def embeddings_backfill(
    space_id: Annotated[
        int | None, typer.Option("--space", help="Default: the only building space.")
    ] = None,
    batch_size: Annotated[int | None, typer.Option(min=1, max=2048)] = None,
) -> None:
    """Embed every chunk the space lacks, then build its index. Safe to stop and rerun."""

    async def run(store: ChunkStore, router: SpaceRouter, s: Settings) -> None:
        spaces = await store.list_spaces()
        if space_id is None:
            building = [sp for sp in spaces if sp.state == "building"]
            if len(building) != 1:
                raise SpaceError(
                    f"{len(building)} building spaces; pick one with --space "
                    f"({', '.join(str(sp.space_id) for sp in spaces)})"
                )
            target = building[0]
        else:
            target = await switch.space(store, space_id)
        embedder = router.embedder_for(target)
        if embedder is None:
            raise NoEmbedderError(
                f"space {target.space_id} uses {target.describe()}; this config has no "
                "embedder for it"
            )

        def progress(r: switch.BackfillReport) -> None:
            typer.echo(
                json.dumps({"batches": r.batches, "embedded": r.embedded, "added": r.added}),
                err=True,
            )

        report = await switch.backfill(
            store,
            target,
            embedder,
            batch_size=batch_size or s.spaces.backfill_batch_size,
            on_batch=progress,
        )
        cost = PriceTable.load(s.pricing_file).estimate(report.usage)
        typer.echo(
            json.dumps(
                {
                    "space_id": target.space_id,
                    "embedded": report.embedded,
                    "added": report.added,
                    "tokens": report.tokens,
                    "cost_usd": cost.usd,
                    "cost_priced": cost.priced,
                    "seconds": round(report.seconds, 1),
                    "index_ready": report.index_ready,
                    "next": f"hybrid-rag embeddings activate {target.space_id}",
                }
            )
        )

    _async.run(_with_spaces("embeddings commands", run))


@embeddings_app.command("activate")
def embeddings_activate(
    space_id: int,
    force: Annotated[
        bool, typer.Option(help="Switch even if the smoke test is below its threshold.")
    ] = False,
    sample: Annotated[int | None, typer.Option(min=1, max=1000)] = None,
) -> None:
    """Switch queries to a complete space (also how to roll back to the standby space)."""

    async def run(store: ChunkStore, router: SpaceRouter, s: Settings) -> None:
        report = await switch.activate(
            router,
            store,
            space_id,
            sample=sample or s.spaces.smoke_sample,
            k=s.spaces.smoke_k,
            min_rate=s.spaces.smoke_min_rate,
            force=force,
        )

        def smoke(r: switch.SmokeResult | None) -> dict[str, object] | None:
            if r is None:
                return None
            return {"space_id": r.space_id, "found": r.found, "sampled": r.sampled, "k": r.k}

        typer.echo(
            json.dumps(
                {
                    "active": _space_json(report.space),
                    "smoke_test": smoke(report.smoke),
                    "previous_space_smoke_test": smoke(report.baseline),
                    "replicas_switch_within_s": s.spaces.refresh_s,
                }
            )
        )

    _async.run(_with_spaces("embeddings commands", run))


@embeddings_app.command("drop")
def embeddings_drop(
    space_id: int,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete a standby or building space and its vectors. Re-creating it means re-embedding."""
    if not yes:
        typer.confirm(
            f"Delete embedding space {space_id} and all of its vectors?", abort=True, err=True
        )

    async def run(store: ChunkStore, _: SpaceRouter, __: Settings) -> None:
        dropped = await switch.drop(store, space_id)
        typer.echo(json.dumps({"dropped": _space_json(dropped)}))

    _async.run(_with_spaces("embeddings commands", run))


# ------------------------------------------------------------------ bench ---


@bench_app.command("seed")
def bench_seed(
    docs: Annotated[int, typer.Option(min=0, help="Synthetic documents to add.")] = 10_000,
    sections: Annotated[int, typer.Option(min=1, help="Sections, so chunks, per document.")] = 10,
    corpus: Annotated[
        Path, typer.Option(exists=True, help="Real documents to include (and take words from).")
    ] = Path("evals/corpus/orbitra_v2"),
    seed: int = 7,
    concurrency: Annotated[int, typer.Option(min=1, max=64)] = 8,
    defer_index: Annotated[
        bool, typer.Option(help="Drop the active space's index while seeding, rebuild it after.")
    ] = True,
) -> None:
    """Fill the Postgres store with the real corpus plus synthetic documents, for load tests."""
    import time

    import psycopg

    from hybrid_rag.bench.seed import seed_documents, synthetic_documents, vocabulary
    from hybrid_rag.storage.postgres import index_name

    s = _postgres_settings("bench seed")

    async def run() -> None:
        store = await build_store(s)
        router = build_space_router(s, store)
        try:
            real = load_paths([corpus])
            words, weights = vocabulary([d.text for d in real])
            synthetic = synthetic_documents(docs, sections, words, weights, seed=seed)
            space, _ = await router.active()
            if defer_index:
                async with await psycopg.AsyncConnection.connect(
                    s.database.url, autocommit=True
                ) as conn:
                    await conn.execute(f"DROP INDEX IF EXISTS {index_name(space.space_id)}")
            started = time.perf_counter()
            pipeline = IngestionPipeline(store, router, s.chunking)
            await pipeline.ingest(real)
            await seed_documents(
                pipeline,
                synthetic,
                s.chunking,
                concurrency=concurrency,
                on_progress=lambda n: typer.echo(json.dumps({"seeded": n}), err=True),
            )
            ingested = time.perf_counter() - started
            if defer_index:
                await store.build_index(space.space_id)
            typer.echo(
                json.dumps(
                    {
                        "documents": len(real) + len(synthetic),
                        "chunks": await store.count_chunks(),
                        "ingest_s": round(ingested, 1),
                        "index_s": round(time.perf_counter() - started - ingested, 1),
                    }
                )
            )
        finally:
            await _close_router(router)
            await store.close()

    _async.run(run())


@bench_app.command("load")
def bench_load(
    url: str = "http://127.0.0.1:8000",
    dataset: Annotated[Path, typer.Option(exists=True)] = Path("evals/datasets/golden_v2.yaml"),
    split: str = "all",
    rates: Annotated[str, typer.Option(help="Requests per second, one step each: 1,2,4")] = "1,2,4",
    requests: Annotated[int | None, typer.Option(min=1, help="Requests per step.")] = None,
    duration: Annotated[
        float | None, typer.Option(min=1.0, help="Seconds per step (requests = rate x seconds).")
    ] = None,
    stream: Annotated[bool, typer.Option(help="Use /v1/query/stream.")] = False,
    api_key: Annotated[str | None, typer.Option(envvar="HRAG_BENCH_KEY")] = None,
    max_cost: Annotated[
        float | None, typer.Option(min=0.0, help="Stop before responses cost more (USD).")
    ] = None,
    cost_estimate: Annotated[float, typer.Option(min=0.0)] = 0.003,
    seed: int = 7,
    timeout: Annotated[float, typer.Option(min=1.0)] = 120.0,
    stop_p95_ms: Annotated[float, typer.Option(min=1.0)] = 30_000.0,
    label: str = "",
    out: Path = Path("evals/load"),
) -> None:
    """Step the request rate up against a running API; report latency per step."""
    import httpx

    from hybrid_rag.bench.load import render_markdown, run_load
    from hybrid_rag.evals.dataset import load_dataset
    from hybrid_rag.evals.runner import git_sha

    if (requests is None) == (duration is None):
        raise typer.BadParameter("give exactly one of --requests and --duration")
    steps = [float(r) for r in rates.split(",") if r.strip()]
    questions = [e.question for e in load_dataset(dataset).examples(split)]

    async def run() -> object:
        # Drop idle connections before the server does (uvicorn: 5 s). Otherwise a request can
        # go out on a connection the server is closing, and fail as a ReadError that has
        # nothing to do with the server's capacity.
        limits = httpx.Limits(
            max_connections=None, max_keepalive_connections=200, keepalive_expiry=2.0
        )
        async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) as client:
            return await run_load(
                client,
                questions,
                steps,
                requests_per_step=requests,
                duration_s=duration,
                endpoint="stream" if stream else "query",
                api_key=api_key,
                seed=seed,
                max_cost_usd=max_cost,
                cost_estimate_usd=cost_estimate,
                stop_p95_ms=stop_p95_ms,
                label=label,
                git_sha=git_sha(),
            )

    # No psycopg here, so the default loop (Proactor on Windows) is fine and has no 512-socket
    # select() limit.
    report = asyncio.run(run())
    from hybrid_rag.bench.load import LoadReport

    assert isinstance(report, LoadReport)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{report.run_id}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    markdown = render_markdown(report)
    (out / f"{report.run_id}.md").write_text(markdown, encoding="utf-8")
    typer.echo(markdown)
    typer.echo(f"wrote {out / report.run_id}.json and .md", err=True)


if __name__ == "__main__":  # pragma: no cover
    app()
