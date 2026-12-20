"""Typer CLI entrypoint (`savant-eval`) for running, estimating, fetching, and reporting."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import dotenv_values, load_dotenv
from rich.console import Console
from rich.table import Table

from savant_eval.config import ReasoningEffort, RunConfig
from savant_eval.corpora.fetchers import (
    fetch_arxiv_papers,
    fetch_oss_repos,
    fetch_sec_filings,
)
from savant_eval.grading.scorecard import compute_scorecard
from savant_eval.live_ui import serve_live_ui
from savant_eval.providers.base import create_provider
from savant_eval.reporting import generate_reports
from savant_eval.runner import (
    estimate_run,
    load_results_jsonl,
    print_estimate_table,
    run_evaluation,
)
from savant_eval.suites import SUITE_GROUPS, SUITE_REGISTRY

app = typer.Typer(
    name="savant-eval",
    help="Complete 4M-context evaluation harness and SSA stress-test suite for SubQ Savant 1.4.",
    no_args_is_help=True,
)
console = Console()


def _load_local_env() -> None:
    """Load `.env` from cwd into os.environ (tolerating outer-quoted lines/aliases, never printing secrets)."""
    env_path = Path.cwd() / ".env"
    load_dotenv(env_path, override=True)
    if os.environ.get("SUBQ_API_KEY"):
        return
    if not env_path.exists():
        return
    try:
        raw = env_path.read_text(encoding="utf-8-sig")
    except OSError:
        return

    # Normalize lines where the entire assignment or key was wrapped in quotes/smart-quotes
    normalized_lines: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip().replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
        if not line or line.startswith("#"):
            continue
        if len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'"):
            line = line[1:-1].strip()
        normalized_lines.append(line)

    parsed = {
        k.strip().strip('"').strip("'"): (v.strip().strip('"').strip("'") if isinstance(v, str) else v)
        for k, v in dotenv_values(stream=io.StringIO("\n".join(normalized_lines))).items()
        if k
    }
    for k, v in parsed.items():
        if v:
            os.environ.setdefault(k, v)

    # Map common key-name aliases or a single bare key line to SUBQ_API_KEY
    for candidate in ("SUBQ_API_KEY", "SAVANT_API_KEY", "SUBQ_KEY", "SUBQ_TOKEN", "API_KEY"):
        val = parsed.get(candidate)
        if val:
            os.environ["SUBQ_API_KEY"] = val
            return

    if len(normalized_lines) == 1 and "=" not in normalized_lines[0]:
        os.environ["SUBQ_API_KEY"] = normalized_lines[0].strip('"').strip("'")


def _load_config(
    config_path: Path | None,
    suites: list[str] | None,
    ladder: list[int] | None,
    efforts: list[str] | None,
    mock: bool,
    budget: float | None,
) -> RunConfig:
    cfg = RunConfig.from_yaml(config_path) if config_path else RunConfig()
    if suites:
        cfg.suites = suites
    if ladder:
        cfg.context_ladder = ladder
    if efforts:
        cfg.efforts = [ReasoningEffort(e) for e in efforts]
    if mock:
        cfg.provider = "mock"
        cfg.model = "subq-savant-1.4-mock"
    if budget is not None:
        cfg.max_budget_usd = budget
    return cfg


@app.command("suites")
def list_suites() -> None:
    """List all available evaluation suites and group aliases."""
    table = Table(title="Available Savant-Eval Suites")
    table.add_column("Suite Name", style="cyan")
    table.add_column("Group")
    for name in SUITE_REGISTRY:
        grp = next((g for g, members in SUITE_GROUPS.items() if g != "all" and name in members), "-")
        table.add_row(name, grp)
    console.print(table)
    console.print(f"[dim]Group aliases: {', '.join(SUITE_GROUPS.keys())}[/dim]")


@app.command("ping")
def ping(
    mock: Annotated[bool, typer.Option("--mock", help="Test against local mock provider.")] = False,
) -> None:
    """Verify SUBQ_API_KEY, streaming TTFT, reasoning_tokens reporting, and prompt caching."""
    _load_local_env()
    cfg = RunConfig(provider="mock" if mock else "subq")
    prov = create_provider(cfg)
    result = prov.ping()
    console.print_json(data=result)
    if not result.get("ok"):
        raise typer.Exit(code=1)


@app.command("estimate")
def estimate(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    suite: Annotated[list[str] | None, typer.Option("--suite", "-s", help="Suites or groups (tier1, tier2, tier3, all)")] = None,
    ladder: Annotated[list[int] | None, typer.Option("--ladder", "-l", help="Context lengths in tokens")] = None,
    effort: Annotated[list[str] | None, typer.Option("--effort", "-e", help="Reasoning efforts: low, high, max")] = None,
) -> None:
    """Preview total cases, input/output tokens, and estimated USD cost before running."""
    cfg = _load_config(config, suite, ladder, effort, mock=False, budget=None)
    est = estimate_run(cfg)
    print_estimate_table(est, console)


@app.command("fetch")
def fetch_corpora(
    target: Annotated[
        str,
        typer.Argument(help="Dataset to fetch: repos | sec | arxiv | all"),
    ] = "all",
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Destination directory")] = Path("data"),
    arxiv_count: Annotated[int, typer.Option("--arxiv-count", help="Number of arXiv papers to fetch")] = 30,
    arxiv_pdfs: Annotated[bool, typer.Option("--arxiv-pdfs/--no-arxiv-pdfs", help="Download full arXiv PDFs")] = True,
) -> None:
    """Fetch real open-source repos, SEC EDGAR filings, and arXiv papers into data/."""
    _load_local_env()
    targets = ["repos", "sec", "arxiv"] if target == "all" else [target]
    for t in targets:
        if t == "repos":
            console.print("[cyan]Fetching open-source repositories (FastAPI, Starlette, Pydantic)...[/cyan]")
            bundles = fetch_oss_repos(data_dir)
            for name, path in bundles.items():
                console.print(f"  [green]OK[/green] {name} -> {path} ({path.stat().st_size / 1e6:.2f} MB)")
        elif t == "sec":
            console.print("[cyan]Fetching SEC EDGAR 10-K/10-Q filings (NVDA, AMD, MSFT)...[/cyan]")
            files = fetch_sec_filings(data_dir)
            console.print(f"  [green]OK[/green] Saved {len(files)} filings in {data_dir / 'sec'}")
        elif t == "arxiv":
            console.print(f"[cyan]Fetching {arxiv_count} arXiv sparse-attention papers...[/cyan]")
            recs = fetch_arxiv_papers(data_dir, max_results=arxiv_count, download_pdfs=arxiv_pdfs)
            console.print(f"  [green]OK[/green] Saved {len(recs)} papers in {data_dir / 'arxiv'}")
        else:
            raise typer.BadParameter(f"Unknown target '{t}'. Use repos, sec, arxiv, or all.")


@app.command("run")
def run_cmd(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    suite: Annotated[list[str] | None, typer.Option("--suite", "-s", help="Suites or groups (tier1, tier2, tier3, all)")] = None,
    ladder: Annotated[list[int] | None, typer.Option("--ladder", "-l", help="Context lengths in tokens")] = None,
    effort: Annotated[list[str] | None, typer.Option("--effort", "-e", help="Reasoning efforts: low, high, max")] = None,
    mock: Annotated[bool, typer.Option("--mock", help="Run offline with MockProvider ($0 cost)")] = False,
    budget: Annotated[float | None, typer.Option("--budget", help="Max spend cap in USD")] = None,
    resume: Annotated[Path | None, typer.Option("--resume", help="Resume an existing results.jsonl ledger")] = None,
    report: Annotated[bool, typer.Option("--report/--no-report", help="Generate charts, MD, and HTML dashboard after run")] = True,
) -> None:
    """Run the Savant 1.4 evaluation harness (supports --mock dry-runs and --resume)."""
    _load_local_env()
    cfg = _load_config(config, suite, ladder, effort, mock=mock, budget=budget)
    ledger_path, results = run_evaluation(cfg, resume_ledger=resume, console=console)

    scorecard = compute_scorecard(results)
    console.print(
        f"\n[bold green]Scorecard Total:[/bold green] {scorecard.total_points:.2f} / "
        f"{scorecard.max_evaluated_points:.0f} ({scorecard.normalized_pct:.1f}%)"
    )

    if report and results:
        outputs = generate_reports(results, ledger_path.parent)
        console.print(f"[bold]HTML Dashboard:[/bold] {outputs['html']}")
        console.print(f"[bold]Markdown Report:[/bold] {outputs['markdown']}")
        console.print(f"[bold]Charts Directory:[/bold] {outputs['charts_dir']}")


@app.command("report")
def report_cmd(
    ledger: Annotated[Path, typer.Argument(help="Path to results.jsonl file")],
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o", help="Output folder (defaults to ledger dir)")] = None,
) -> None:
    """Build 100-point scorecard, PNG charts, Markdown, and HTML dashboard from a JSONL ledger."""
    results = load_results_jsonl(ledger)
    if not results:
        console.print(f"[red]No results found in {ledger}[/red]")
        raise typer.Exit(code=1)
    out = output_dir or ledger.parent
    outputs = generate_reports(results, out)
    sc = compute_scorecard(results)
    console.print(
        f"[bold green]Generated report[/bold green] — Scorecard: {sc.total_points:.2f} / "
        f"{sc.max_evaluated_points:.0f} ({sc.normalized_pct:.1f}%)"
    )
    for k, v in outputs.items():
        console.print(f"  {k}: {v}")


@app.command("ui")
def ui_cmd(
    results_dir: Annotated[Path, typer.Option("--results-dir", help="Results directory to watch")] = Path("results"),
    run_dir: Annotated[Path | None, typer.Option("--run-dir", help="Specific run directory to watch")] = None,
    port: Annotated[int, typer.Option("--port", "-p", help="Local port for the live runner dashboard")] = 8765,
) -> None:
    """Launch the live streaming runner & logs web dashboard (open http://127.0.0.1:<port>)."""
    serve_live_ui(results_dir=results_dir, run_dir=run_dir, port=port)


if __name__ == "__main__":
    app()
