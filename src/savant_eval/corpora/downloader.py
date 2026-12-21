"""Unified interactive & non-interactive IRL data downloader for `savant-eval download`.

Supports downloading all 8 real-world data categories in one go or selecting individual
categories via CLI arguments (`repos sec xbrl ...`), `--interactive` checklist menu,
cached-file skipping with optional `--force` refresh, live Rich progress feedback,
and a final per-category 4M-context readiness summary table.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Prompt
from rich.table import Table

from savant_eval.corpora.fetchers import (
    extract_arxiv_figure_images,
    fetch_arxiv_papers,
    fetch_github_issues_and_ci_logs,
    fetch_oss_repos,
    fetch_sec_exhibit10_contracts,
    fetch_sec_filings,
    fetch_sec_pdfs,
    fetch_sec_xbrl_facts,
    summarize_corpus_tokens,
)
from savant_eval.corpora.oracles import discover_and_pin_verified_bugs


@dataclass(frozen=True)
class CategorySpec:
    key: str
    label: str
    description: str
    target_tokens: int  # 0 means asset-count-based rather than token-based
    min_assets: int


DOWNLOAD_CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec("repos", "OSS Repositories", "FastAPI, Pydantic, Starlette (+200 commits & verified_bugs.json)", 4_000_000, 1000),
    CategorySpec("sec", "SEC 10-K/10-Q Filings", "12 public companies' real SEC EDGAR 10-K/10-Q filings", 4_000_000, 60),
    CategorySpec("xbrl", "SEC XBRL Facts", "Official SEC EDGAR companyfacts JSON ground-truth oracle", 0, 12),
    CategorySpec("contracts", "SEC Exhibit-10 Contracts", "Real SEC EX-10.* material contracts for Tier 2 Legal", 500_000, 15),
    CategorySpec("pdfs", "SEC Native PDF Exhibits", "Real native SEC EDGAR PDF filings/exhibits for Tier 2 Finance", 0, 2),
    CategorySpec("arxiv", "arXiv Full-Text Papers", "200+ ML/long-context papers + catalog.json for Tier 2 Science", 4_000_000, 150),
    CategorySpec("figures", "arXiv Figure PNGs", "Real extracted paper charts/diagrams for Tier 2 Multimodal", 0, 6),
    CategorySpec("logs", "GitHub Issues & CI Logs", "Real high-comment GitHub Issue/PR threads for Tier 2 Agentic", 200_000, 20),
)

VALID_CATEGORY_KEYS: tuple[str, ...] = tuple(c.key for c in DOWNLOAD_CATEGORIES)


def _clear_category_cache(data_dir: Path, category: str) -> None:
    """Delete cached manifests/files for a category when `--force` refresh is requested."""
    targets: dict[str, list[Path]] = {
        "repos": [
            data_dir / "repos" / "verified_bugs.json",
            *(list((data_dir / "repos").glob("*_manifest.json")) if (data_dir / "repos").exists() else []),
        ],
        "sec": [data_dir / "sec" / "filings_manifest.json"],
        "xbrl": [data_dir / "sec" / "xbrl"],
        "contracts": [data_dir / "sec" / "contracts"],
        "pdfs": [data_dir / "sec" / "pdfs"],
        "arxiv": [data_dir / "arxiv" / "catalog.json"],
        "figures": [data_dir / "arxiv" / "figures"],
        "logs": [data_dir / "logs"],
    }
    for p in targets.get(category, []):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink(missing_ok=True)


def prompt_interactive_categories(console: Console, data_dir: Path) -> list[str]:
    """Show an interactive numbered checklist menu so users can pick categories or `all`."""
    cov = summarize_corpus_tokens(data_dir)
    table = Table(title="Select Real-World Data Categories to Download")
    table.add_column("#", justify="right", style="bold cyan")
    table.add_column("Category", style="bold")
    table.add_column("Cached Assets", justify="right")
    table.add_column("Cached Tokens", justify="right")
    table.add_column("Description")

    for idx, spec in enumerate(DOWNLOAD_CATEGORIES, start=1):
        info = cov.get(spec.key, {"files": 0, "tokens": 0})
        tok_str = f"{info['tokens']:,}" if info["tokens"] else "-"
        table.add_row(str(idx), spec.key, str(info["files"]), tok_str, spec.description)
    console.print(table)
    console.print(
        "[dim]Enter `all`, comma-separated numbers (e.g. `1,2,6`), or category names (e.g. `repos,sec`).[/dim]"
    )
    raw = Prompt.ask("Categories to download", default="all", console=console).strip().lower()
    if not raw or raw == "all":
        return list(VALID_CATEGORY_KEYS)

    chosen: list[str] = []
    for token in [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]:
        if token.isdigit():
            i = int(token)
            if 1 <= i <= len(DOWNLOAD_CATEGORIES):
                key = DOWNLOAD_CATEGORIES[i - 1].key
                if key not in chosen:
                    chosen.append(key)
        elif token in VALID_CATEGORY_KEYS and token not in chosen:
            chosen.append(token)
    return chosen or list(VALID_CATEGORY_KEYS)


def print_readiness_table(data_dir: Path, console: Console) -> dict[str, dict[str, Any]]:
    """Print a per-category real token/file coverage & 4M-context readiness summary table."""
    cov = summarize_corpus_tokens(data_dir)
    table = Table(title="Real-World Corpus Readiness Summary (data/)")
    table.add_column("Category", style="cyan")
    table.add_column("Assets / Files", justify="right")
    table.add_column("Exact BPE Tokens", justify="right")
    table.add_column("Target", justify="right")
    table.add_column("Status", justify="center")

    grand_tokens = 0
    for spec in DOWNLOAD_CATEGORIES:
        info = cov.get(spec.key, {"files": 0, "tokens": 0})
        files = int(info["files"])
        toks = int(info["tokens"])
        grand_tokens += toks

        tok_str = f"{toks:,}" if toks else "-"
        target_str = f"{spec.target_tokens / 1e6:.1f}M tok" if spec.target_tokens >= 1_000_000 else (
            f"{spec.target_tokens // 1000}K tok" if spec.target_tokens else f">= {spec.min_assets} files"
        )
        if spec.target_tokens > 0:
            if toks >= spec.target_tokens:
                status = "[bold green]READY[/bold green]"
            elif toks > 0:
                status = "[yellow]PARTIAL[/yellow]"
            else:
                status = "[bold red]MISSING[/bold red]"
        else:
            if files >= spec.min_assets:
                status = "[bold green]READY[/bold green]"
            elif files > 0:
                status = "[yellow]PARTIAL[/yellow]"
            else:
                status = "[bold red]MISSING[/bold red]"

        table.add_row(spec.key, f"{files:,}", tok_str, target_str, status)

    table.add_section()
    table.add_row(
        "[bold]TOTAL REAL TEXT[/bold]",
        "-",
        f"[bold]{grand_tokens:,}[/bold]",
        "[bold]4M+ ready[/bold]",
        "[bold green]OK[/bold green]" if grand_tokens >= 10_000_000 else "[yellow]INCOMPLETE[/yellow]",
    )
    console.print(table)
    return cov


def run_downloader(
    data_dir: Path,
    categories: list[str],
    console: Console,
    *,
    force: bool = False,
    history_depth: int = 200,
    arxiv_count: int = 215,
    arxiv_pdfs: bool = True,
) -> dict[str, dict[str, Any]]:
    """Execute real-world corpus downloads with live progress, caching, and readiness summary."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cov_before = summarize_corpus_tokens(data_dir)
    spec_by_key = {c.key: c for c in DOWNLOAD_CATEGORIES}

    def _run_repos() -> str:
        summaries = fetch_oss_repos(data_dir, history_depth=history_depth)
        vb_path = data_dir / "repos" / "verified_bugs.json"
        if force or not vb_path.exists():
            bugs = discover_and_pin_verified_bugs(data_dir, repos=("starlette",), max_bugs=5)
            bug_note = f", pinned {len(bugs)} verified git bugs"
        else:
            bug_note = ", verified_bugs.json cached"
        tot_tok = sum(s["total_tokens"] for s in summaries.values())
        return f"{len(summaries)} repos ({tot_tok:,} tok{bug_note})"

    def _run_sec() -> str:
        rows = fetch_sec_filings(data_dir)
        return f"{len(rows)} filings ({sum(r['tokens'] for r in rows):,} tok)"

    def _run_contracts() -> str:
        rows = fetch_sec_exhibit10_contracts(data_dir)
        return f"{len(rows)} EX-10 contracts ({sum(r['tokens'] for r in rows):,} tok)"

    def _run_arxiv() -> str:
        rows = fetch_arxiv_papers(data_dir, max_results=arxiv_count, download_pdfs=arxiv_pdfs)
        return f"{len(rows)} papers ({sum(r['token_count'] for r in rows):,} tok)"

    def _run_logs() -> str:
        rows = fetch_github_issues_and_ci_logs(data_dir)
        return f"{len(rows)} GitHub threads ({sum(r['tokens'] for r in rows):,} tok)"

    handlers: dict[str, Callable[[], str]] = {
        "repos": _run_repos,
        "sec": _run_sec,
        "xbrl": lambda: f"{len(fetch_sec_xbrl_facts(data_dir))} XBRL JSON files",
        "contracts": _run_contracts,
        "pdfs": lambda: f"{len(fetch_sec_pdfs(data_dir))} native SEC PDFs",
        "arxiv": _run_arxiv,
        "figures": lambda: f"{len(extract_arxiv_figure_images(data_dir))} figure PNGs",
        "logs": _run_logs,
    }

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        for key in categories:
            spec = spec_by_key[key]
            existing = cov_before.get(key, {"files": 0, "tokens": 0})
            already_ready = (
                not force
                and (
                    (spec.target_tokens > 0 and existing["tokens"] >= spec.target_tokens)
                    or (spec.target_tokens == 0 and existing["files"] >= spec.min_assets)
                )
            )
            # For repos, also verify verified_bugs.json exists before skipping
            if key == "repos" and not (data_dir / "repos" / "verified_bugs.json").exists():
                already_ready = False

            if already_ready:
                console.print(
                    f"  [dim]SKIP[/dim] [cyan]{key}[/cyan] (already cached: "
                    f"{existing['files']:,} files"
                    + (f", {existing['tokens']:,} tok" if existing["tokens"] else "")
                    + "; pass `--force` to refresh)"
                )
                continue

            if force:
                _clear_category_cache(data_dir, key)

            task_id = progress.add_task(f"Downloading [bold cyan]{key}[/bold cyan] ({spec.label})...", total=None)
            detail = handlers[key]()
            progress.remove_task(task_id)
            console.print(f"  [bold green]OK[/bold green]   [cyan]{key}[/cyan]: {detail}")

    return print_readiness_table(data_dir, console)


def resolve_download_selection(
    targets: list[str] | None,
    *,
    interactive: bool,
    console: Console,
    data_dir: Path,
) -> list[str]:
    """Resolve CLI targets or launch interactive menu when `--interactive` or TTY with no args."""
    if interactive or (not targets and sys.stdin.isatty()):
        return prompt_interactive_categories(console, data_dir)
    if not targets:
        return list(VALID_CATEGORY_KEYS)

    resolved: list[str] = []
    for raw in targets:
        for tok in [p.strip().lower() for p in raw.split(",") if p.strip()]:
            if tok == "all":
                return list(VALID_CATEGORY_KEYS)
            if tok not in VALID_CATEGORY_KEYS:
                valid = ", ".join([*VALID_CATEGORY_KEYS, "all"])
                raise ValueError(f"Unknown category '{tok}'. Valid options: {valid}.")
            if tok not in resolved:
                resolved.append(tok)
    return resolved
