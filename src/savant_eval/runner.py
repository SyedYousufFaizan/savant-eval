"""Resumable JSONL evaluation runner and pre-flight cost estimator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from savant_eval.config import (
    EvalCase,
    EvalResult,
    GradeResult,
    ReasoningEffort,
    RunConfig,
    UsageMetrics,
)
from savant_eval.grading.deterministic import grade_case
from savant_eval.providers.base import SUBQ_SAVANT_14_PRICING, BaseProvider, create_provider
from savant_eval.suites import iter_eval_cases, resolve_suite_names
from savant_eval.token_utils import format_tokens


@dataclass
class CostEstimate:
    total_cases: int
    total_input_tokens: int
    estimated_cached_tokens: int
    estimated_output_tokens: int
    estimated_input_cost_usd: float
    estimated_output_cost_usd: float
    estimated_total_cost_usd: float
    per_suite: dict[str, dict[str, Any]]


_EST_REASONING_TOKENS = {
    ReasoningEffort.LOW: 700,
    ReasoningEffort.HIGH: 2_800,
    ReasoningEffort.MAX: 7_500,
}


def estimate_run(config: RunConfig) -> CostEstimate:
    """Estimate cases, token counts, and USD spend without constructing giant corpora."""
    suites = resolve_suite_names(config.suites)
    per_suite: dict[str, dict[str, Any]] = {}
    total_cases = 0
    total_in = 0
    total_cached = 0
    total_out = 0

    def _add(suite: str, n_cases: int, tokens_per_case: int, effort: ReasoningEffort, cached_frac: float = 0.0) -> None:
        nonlocal total_cases, total_in, total_cached, total_out
        in_tok = n_cases * tokens_per_case
        c_tok = int(in_tok * cached_frac)
        out_tok = n_cases * (_EST_REASONING_TOKENS[effort] + 350)
        total_cases += n_cases
        total_in += in_tok
        total_cached += c_tok
        total_out += out_tok
        entry = per_suite.setdefault(suite, {"cases": 0, "input_tokens": 0, "est_cost_usd": 0.0})
        entry["cases"] += n_cases
        entry["input_tokens"] += in_tok
        _, _, _, cost = SUBQ_SAVANT_14_PRICING.compute_cost(in_tok, c_tok, out_tok)
        entry["est_cost_usd"] = round(entry["est_cost_usd"] + cost, 4)

    eff0 = config.efforts[0]
    for s in suites:
        if s == "tier1_niah":
            for L in config.context_ladder:
                for e in config.efforts:
                    _add(s, len(config.tier1_depths), L, e)
        elif s in ("tier1_multihop", "tier1_aggregation", "tier1_overrides", "tier1_abstention"):
            for L in config.context_ladder:
                for e in config.efforts:
                    _add(s, 1, L, e)
        elif s == "tier2_code":
            _add(s, 3, config.tier2_code_tokens, eff0)
        elif s == "tier2_legal":
            _add(s, 1, config.tier2_legal_tokens, eff0)
        elif s == "tier2_finance":
            _add(s, 2, config.tier2_finance_tokens, eff0)
        elif s == "tier2_science":
            _add(s, 1, config.tier2_science_tokens, eff0)
        elif s == "tier2_multimodal":
            _add(s, 1, config.tier2_multimodal_tokens, eff0)
        elif s == "tier2_agentic":
            _add(s, 1, config.tier2_agentic_tokens, eff0)
        elif s == "tier3_cache":
            _add(s, 1, config.tier3_cache_tokens, eff0, cached_frac=0.0)
            _add(s, 1, config.tier3_cache_tokens, eff0, cached_frac=0.95)
        elif s == "tier3_effort_sweep":
            L = min(1_000_000, max(config.context_ladder))
            # Switching reasoning_effort invalidates SubQ prompt cache -> estimate uncached input accurately
            _add(s, 1, L, ReasoningEffort.LOW, cached_frac=0.0)
            _add(s, 1, L, ReasoningEffort.HIGH, cached_frac=0.0)
            _add(s, 1, L, ReasoningEffort.MAX, cached_frac=0.0)
        elif s == "tier3_ceiling":
            for L in config.tier3_ceiling_tokens:
                _add(s, 1, L, eff0)

    in_cost, cache_cost, out_cost, tot_cost = SUBQ_SAVANT_14_PRICING.compute_cost(
        total_in, total_cached, total_out
    )
    return CostEstimate(
        total_cases=total_cases,
        total_input_tokens=total_in,
        estimated_cached_tokens=total_cached,
        estimated_output_tokens=total_out,
        estimated_input_cost_usd=round(in_cost + cache_cost, 4),
        estimated_output_cost_usd=round(out_cost, 4),
        estimated_total_cost_usd=round(tot_cost, 4),
        per_suite=per_suite,
    )


def load_results_jsonl(path: Path) -> list[EvalResult]:
    """Read all serialized EvalResult records from a JSONL ledger."""
    results: list[EvalResult] = []
    if not path.exists():
        return results
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        results.append(EvalResult.model_validate_json(line))
    return results


def _append_result(path: Path, result: EvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(result.model_dump_json() + "\n")


def _append_log(log_path: Path, message: str) -> None:
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts} UTC] {message}\n")


def _write_status(
    run_dir: Path,
    results_dir: Path,
    status_data: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps(status_data, indent=2), encoding="utf-8")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest_run.json").write_text(
        json.dumps({"run_id": status_data["run_id"], "run_dir": str(run_dir.resolve())}, indent=2),
        encoding="utf-8",
    )


def run_evaluation(
    config: RunConfig,
    provider: BaseProvider | None = None,
    resume_ledger: Path | None = None,
    run_id: str | None = None,
    console: Console | None = None,
) -> tuple[Path, list[EvalResult]]:
    """Execute configured suites sequentially, streaming results to a resumable JSONL ledger."""
    console = console or Console()
    prov = provider or create_provider(config)

    if resume_ledger is not None:
        ledger_path = resume_ledger
        resolved_run_id = run_id or ledger_path.parent.name
        existing = load_results_jsonl(ledger_path)
        completed_ids = {r.case_id for r in existing if r.status == "ok"}
        cumulative_cost = sum(r.usage.total_cost_usd for r in existing)
        results = list(existing)
        console.print(
            f"[cyan]Resuming ledger[/cyan] {ledger_path} "
            f"({len(completed_ids)} completed, ${cumulative_cost:.4f} spent so far)"
        )
    else:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        resolved_run_id = run_id or f"{config.name}_{ts}"
        run_dir = config.results_dir / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = run_dir / "results.jsonl"
        (run_dir / "config.json").write_text(
            config.model_dump_json(indent=2), encoding="utf-8"
        )
        completed_ids = set()
        cumulative_cost = 0.0
        results = []

    est = estimate_run(config)
    run_dir = ledger_path.parent
    log_path = run_dir / "run.log"
    status_state: dict[str, Any] = {
        "run_id": resolved_run_id,
        "provider": prov.name,
        "model": prov.model,
        "status": "running",
        "planned_cases": est.total_cases,
        "current_case": None,
        "est_cost_usd": est.estimated_total_cost_usd,
    }
    _write_status(run_dir, config.results_dir, status_state)
    start_msg = (
        f"Starting Run ID={resolved_run_id} | provider={prov.name} ({prov.model}) | "
        f"planned={est.total_cases} cases | est_cost=${est.estimated_total_cost_usd:.3f}"
    )
    _append_log(log_path, start_msg)
    console.print(
        f"[bold]Run ID:[/bold] {resolved_run_id} | [bold]Provider:[/bold] {prov.name} ({prov.model}) | "
        f"[bold]Planned Cases:[/bold] {est.total_cases} | [bold]Est. Cost:[/bold] ${est.estimated_total_cost_usd:.3f}"
    )

    idx = 0
    for case in iter_eval_cases(config):
        idx += 1
        if case.case_id in completed_ids:
            _append_log(log_path, f"[{idx}/{est.total_cases}] SKIP (already completed): {case.case_id}")
            console.print(f"[dim][{idx}/{est.total_cases}] SKIP (already completed): {case.case_id}[/dim]")
            continue

        if cumulative_cost >= config.max_budget_usd and prov.name != "mock":
            msg = (
                f"Budget cap reached (${cumulative_cost:.4f} >= ${config.max_budget_usd:.2f}). "
                f"Halting safely; resume later with --resume {ledger_path}"
            )
            _append_log(log_path, msg)
            console.print(f"[bold red]{msg}[/bold red]")
            break

        status_state["current_case"] = f"[{idx}/{est.total_cases}] {case.case_id} ({format_tokens(case.target_context_tokens)}, {case.reasoning_effort.value})"
        _write_status(run_dir, config.results_dir, status_state)
        _append_log(
            log_path,
            f"[{idx}/{est.total_cases}] Running {case.case_id} "
            f"({format_tokens(case.target_context_tokens)}, effort={case.reasoning_effort.value})...",
        )
        console.print(
            f"[cyan][{idx}/{est.total_cases}][/cyan] Running [bold]{case.case_id}[/bold] "
            f"({format_tokens(case.target_context_tokens)}, effort={case.reasoning_effort.value})..."
        )
        result = _execute_single_case(resolved_run_id, prov, case)
        _append_result(ledger_path, result)
        results.append(result)
        cumulative_cost += result.usage.total_cost_usd

        if result.status == "ok":
            verdict = "PASS" if result.grade.passed else "FAIL"
            badge = "[bold green]PASS[/bold green]" if result.grade.passed else "[bold red]FAIL[/bold red]"
            summary_line = (
                f"  -> {verdict} score={result.grade.score:.3f} | "
                f"TTFT={result.usage.ttft_sec:.2f}s | total={result.usage.total_sec:.2f}s | "
                f"in={format_tokens(result.usage.prompt_tokens)} (cached={format_tokens(result.usage.cached_tokens)}) | "
                f"reason={result.usage.reasoning_tokens} | cost=${result.usage.total_cost_usd:.4f}"
            )
            if result.grade.failure_reason:
                summary_line += f" | note={result.grade.failure_reason}"
            _append_log(log_path, summary_line)
            console.print(
                f"  -> {badge} score={result.grade.score:.3f} | "
                f"TTFT={result.usage.ttft_sec:.2f}s | total={result.usage.total_sec:.2f}s | "
                f"in={format_tokens(result.usage.prompt_tokens)} (cached={format_tokens(result.usage.cached_tokens)}) | "
                f"reason={result.usage.reasoning_tokens} | cost=${result.usage.total_cost_usd:.4f}"
            )
        else:
            _append_log(log_path, f"  -> ERROR: {result.error_message}")
            console.print(f"  -> [bold red]ERROR[/bold red]: {result.error_message}")

    status_state["status"] = "done"
    status_state["current_case"] = None
    _write_status(run_dir, config.results_dir, status_state)
    _append_log(log_path, f"FINISHED run {resolved_run_id} | total_cases={len(results)} | spend=${cumulative_cost:.4f}")
    return ledger_path, results


def _execute_single_case(
    run_id: str,
    provider: BaseProvider,
    case: EvalCase,
) -> EvalResult:
    try:
        resp = provider.complete(case)
        grade = grade_case(case, resp.text, resp.tool_calls)
        return EvalResult(
            run_id=run_id,
            provider=provider.name,
            model=provider.model,
            case_id=case.case_id,
            suite=case.suite,
            tier=case.tier,
            bucket=case.bucket,
            title=case.title,
            target_context_tokens=case.target_context_tokens,
            reasoning_effort=case.reasoning_effort,
            cache_phase=case.cache_phase,
            status="ok",
            raw_response=resp.text[:8000],
            tool_calls=resp.tool_calls,
            finish_reason=resp.finish_reason,
            usage=resp.usage,
            grade=grade,
            metadata=case.metadata,
        )
    except Exception as exc:  # noqa: BLE001 — capture any runtime/API error into the JSONL ledger
        return EvalResult(
            run_id=run_id,
            provider=provider.name,
            model=provider.model,
            case_id=case.case_id,
            suite=case.suite,
            tier=case.tier,
            bucket=case.bucket,
            title=case.title,
            target_context_tokens=case.target_context_tokens,
            reasoning_effort=case.reasoning_effort,
            cache_phase=case.cache_phase,
            status="error",
            error_message=f"{type(exc).__name__}: {exc}",
            usage=UsageMetrics(),
            grade=GradeResult(passed=False, score=0.0, failure_reason=str(exc)),
            metadata=case.metadata,
        )


def print_estimate_table(est: CostEstimate, console: Console) -> None:
    """Render a clean Rich breakdown table of planned tokens and USD cost."""
    table = Table(title="Savant 1.4 Pre-Flight Cost & Token Estimate")
    table.add_column("Suite", style="cyan")
    table.add_column("Cases", justify="right")
    table.add_column("Input Tokens", justify="right")
    table.add_column("Est. Cost (USD)", justify="right", style="green")

    for suite, info in est.per_suite.items():
        table.add_row(
            suite,
            str(info["cases"]),
            format_tokens(info["input_tokens"]),
            f"${info['est_cost_usd']:.4f}",
        )
    table.add_section()
    table.add_row(
        "TOTAL",
        str(est.total_cases),
        f"{format_tokens(est.total_input_tokens)} ({format_tokens(est.estimated_cached_tokens)} cached)",
        f"${est.estimated_total_cost_usd:.4f}",
        style="bold",
    )
    console.print(table)
    console.print(
        f"[dim]Pricing: $0.10/1M input | $0.01/1M cached input | $0.50/1M output (incl. reasoning tokens). "
        f"Est. output tokens: {est.estimated_output_tokens:,} (${est.estimated_output_cost_usd:.4f}).[/dim]"
    )
