"""Quality gate, Markdown rendering, report comparison and threshold calibration."""

from collections.abc import Sequence

from hybrid_rag.evals.metrics import abstention_metrics
from hybrid_rag.evals.schemas import (
    CalibrationPoint,
    CalibrationReport,
    EvalGate,
    EvalReport,
    EvalSummary,
)

# Reasons that are decided *after* the gate; they recur at every threshold.
_POST_GATE = {"model_abstained", "citation_verification_failed", "no_candidates"}


def calibrate(report: EvalReport, thresholds: Sequence[float] | None = None) -> CalibrationReport:
    """Sweep ``min_rerank_score`` over a report produced with the gate disabled."""
    if any(
        r.abstention_reason == "low_retrieval_confidence" for r in report.examples if not r.error
    ):
        raise ValueError("calibration needs a run with abstention.min_rerank_score = 0")
    grid = list(thresholds or [round(0.05 * i, 2) for i in range(21)])
    rows = [r for r in report.examples if r.error is None]
    points = []
    for t in grid:
        pairs = [
            (r.answerable, (r.abstention_reason in _POST_GATE) or r.retrieval_confidence < t)
            for r in rows
        ]
        skipped = sum(1 for r in rows if r.retrieval_confidence < t) / len(rows) if rows else 0.0
        points.append(
            CalibrationPoint(
                threshold=t, abstention=abstention_metrics(pairs), generation_skipped=skipped
            )
        )
    # Best accuracy; on a plateau take its middle - the choice least sensitive to drift.
    top = max(p.abstention.accuracy for p in points)
    plateau = [p for p in points if p.abstention.accuracy == top]
    best = plateau[(len(plateau) - 1) // 2]
    return CalibrationReport(
        run_id=report.run_id, points=tuple(points), recommended_threshold=best.threshold
    )


def render_calibration(cal: CalibrationReport) -> str:
    lines = [
        f"# Abstention threshold calibration (`{cal.run_id}`)",
        "",
        "| min_rerank_score | Accuracy | Abstention precision | Abstention recall | "
        "False abstention | LLM calls skipped |",
        "|---|---|---|---|---|---|",
    ]
    for p in cal.points:
        mark = " **<- recommended**" if p.threshold == cal.recommended_threshold else ""
        a = p.abstention
        lines.append(
            f"| {p.threshold:.2f}{mark} | {a.accuracy:.3f} | {a.precision:.3f} | "
            f"{a.recall:.3f} | {a.false_abstention_rate:.3f} | {p.generation_skipped:.0%} |"
        )
    return "\n".join(lines) + "\n"


def evaluate_gate(summary: EvalSummary, gate: EvalGate) -> list[str]:
    failures: list[str] = []
    if summary.n_errors:
        failures.append(f"{summary.n_errors} example(s) errored")

    def check(name: str, value: float | None, minimum: float | None) -> None:
        if minimum is None:
            return
        if value is None:
            failures.append(f"{name} not computed (required >= {minimum:.2f})")
        elif value < minimum:
            failures.append(f"{name} {value:.3f} < {minimum:.2f}")

    check("recall@5", summary.recall_at_k.get(5), gate.min_recall_at_5)
    check("mrr", summary.mrr, gate.min_mrr)
    check("groundedness", summary.groundedness, gate.min_groundedness)
    check("abstention_accuracy", summary.abstention.accuracy, gate.min_abstention_accuracy)
    check("must_include_hit_rate", summary.must_include_hit_rate, gate.min_must_include_hit_rate)
    if (
        gate.max_forbidden_content_rate is not None
        and summary.forbidden_content_rate is not None
        and summary.forbidden_content_rate > gate.max_forbidden_content_rate
    ):
        failures.append(
            f"forbidden_content_rate {summary.forbidden_content_rate:.3f} > "
            f"{gate.max_forbidden_content_rate:.3f}"
        )
    if gate.max_p95_latency_ms is not None and summary.latency.p95_ms > gate.max_p95_latency_ms:
        failures.append(
            f"p95 latency {summary.latency.p95_ms:.1f}ms > {gate.max_p95_latency_ms:.1f}ms"
        )
    return failures


def _f(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: EvalReport, *, max_failures: int = 15) -> str:
    s = report.summary
    lines = [
        f"# Eval report `{report.run_id}`",
        "",
        f"- Dataset: **{report.dataset}** v{report.dataset_version} "
        f"({s.n_examples} examples: {s.n_answerable} answerable, {s.n_unanswerable} unanswerable)",
        f"- Models: embedding `{report.models['embedding']}`, reranker "
        f"`{report.models['reranker']}`, LLM `{report.models['llm']}`"
        + (f", judge `{report.models['judge']}`" if "judge" in report.models else ""),
        f"- Split: `{report.config.split}` - mode: `{report.config.mode}` - "
        f"groundedness: `{report.config.groundedness}` - "
        f"settings fingerprint `{report.settings_fingerprint}` - git `{report.git_sha or 'n/a'}`",
        f"- Gate: **{'PASSED' if s.gate_passed else 'FAILED'}**"
        + ("" if s.gate_passed else " - " + "; ".join(s.gate_failures)),
        *(
            [
                "- Latency here is in-process time only: every model call was served from the "
                "cassette. Measure real latency with a `live` or `record` run."
            ]
            if report.config.mode == "replay"
            else []
        ),
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k, v in sorted(s.recall_at_k.items()):
        lines.append(f"| Recall@{k} | {_f(v)} |")
    cost = f"${s.total_cost_usd:.4f}" + ("" if s.cost_priced else " (some models unpriced)")
    lines += [
        f"| MRR | {_f(s.mrr)} |",
        f"| Groundedness ({report.config.groundedness}) | {_f(s.groundedness)} |",
        *(
            [f"| Groundedness, lexical | {_f(s.groundedness_lexical)} |"]
            if report.config.groundedness == "llm_judge"
            else []
        ),
        f"| Citation precision | {_f(s.citation_precision)} |",
        f"| Answer fact hit rate (must_include) | {_f(s.must_include_hit_rate)} |",
        f"| Forbidden content rate (must_not_include) | {_f(s.forbidden_content_rate)} |",
        f"| Answers that lost an uncited sentence | {_f(s.dropped_sentence_rate)} |",
        f"| Answers that needed a citation repair call | {_f(s.citation_repair_rate)} |",
        f"| Abstention accuracy | {_f(s.abstention.accuracy)} |",
        f"| Abstention precision / recall | {_f(s.abstention.precision)} / "
        f"{_f(s.abstention.recall)} |",
        f"| False abstention rate | {_f(s.abstention.false_abstention_rate)} |",
        f"| Latency p50 / p95 (ms) | {_f(s.latency.p50_ms, 1)} / {_f(s.latency.p95_ms, 1)} |",
        f"| Total cost | {cost} |",
        "",
        *(
            [
                "## Cost by model",
                "",
                "| Model | USD |",
                "|---|---|",
                *(f"| `{m}` | ${usd:.4f} |" for m, usd in s.cost_by_model_usd.items()),
                "",
            ]
            if s.cost_by_model_usd
            else []
        ),
        "## Latency by stage (ms)",
        "",
        "| Stage | p50 | p95 |",
        "|---|---|---|",
    ]
    for stage, p50 in s.latency.by_stage_p50_ms.items():
        lines.append(f"| {stage} | {p50:.2f} | {s.latency.by_stage_p95_ms[stage]:.2f} |")
    if s.by_tag:
        lines += [
            "",
            "## By tag",
            "",
            "| Tag | n | Recall@5 | MRR | Abstention acc. | Groundedness |",
            "|---|---|---|---|---|---|",
        ]
        for tag, t in s.by_tag.items():
            lines.append(
                f"| {tag} | {t.n} | {_f(t.recall_at_5)} | {_f(t.mrr)} | "
                f"{_f(t.abstention_accuracy)} | {_f(t.groundedness)} |"
            )
    failures = [
        r
        for r in report.examples
        if r.error
        or not r.abstention_correct
        or (r.answerable and r.recall_at_k.get(report.config.max_k, 1.0) < 1.0)
    ]
    if failures:
        lines += ["", f"## Failures ({len(failures)})", ""]
        for r in failures[:max_failures]:
            if r.error:
                why = f"error: {r.error}"
            elif not r.abstention_correct:
                why = "abstained on answerable" if r.abstained else "answered unanswerable"
            else:
                why = f"missed evidence (recall@{report.config.max_k} < 1)"
            lines.append(f"- `{r.example_id}` - {why}: _{r.question}_")
        if len(failures) > max_failures:
            lines.append(f"- ... and {len(failures) - max_failures} more")
    return "\n".join(lines) + "\n"


def compare_markdown(base: EvalReport, head: EvalReport) -> str:
    """Side-by-side of two runs (e.g. main vs. a branch, or two model configs)."""
    b, h = base.summary, head.summary
    rows: list[tuple[str, float | None, float | None]] = [
        *(
            (f"Recall@{k}", b.recall_at_k.get(k), h.recall_at_k.get(k))
            for k in sorted(h.recall_at_k)
        ),
        ("MRR", b.mrr, h.mrr),
        ("Groundedness", b.groundedness, h.groundedness),
        ("Citation precision", b.citation_precision, h.citation_precision),
        ("Abstention accuracy", b.abstention.accuracy, h.abstention.accuracy),
        ("Latency p95 (ms)", b.latency.p95_ms, h.latency.p95_ms),
    ]
    out = [
        f"| Metric | {base.run_id} | {head.run_id} | Delta |",
        "|---|---|---|---|",
    ]
    for name, x, y in rows:
        delta = "n/a" if x is None or y is None else f"{y - x:+.3f}"
        out.append(f"| {name} | {_f(x)} | {_f(y)} | {delta} |")
    return "\n".join(out) + "\n"
