"""Publication-ready charts, Markdown summary, and standalone interactive HTML dashboard."""

from __future__ import annotations

import base64
import html
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from savant_eval.config import EvalResult
from savant_eval.grading.scorecard import ScorecardReport, compute_scorecard
from savant_eval.token_utils import format_tokens


def _plot_accuracy_vs_context(results: list[EvalResult], out_path: Path) -> Path | None:
    tier1 = [r for r in results if r.status == "ok" and r.suite.startswith("tier1_")]
    if not tier1:
        return None

    by_suite_len: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    all_lengths = sorted({r.target_context_tokens for r in tier1})
    for r in tier1:
        by_suite_len[r.suite][r.target_context_tokens].append(r.grade.score * 100.0)

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=160)
    palette = {
        "tier1_niah": ("#2563EB", "o", "Multi-Depth NIAH"),
        "tier1_multihop": ("#7C3AED", "s", "4-Hop Chain"),
        "tier1_aggregation": ("#DC2626", "^", "Global Aggregation"),
        "tier1_overrides": ("#D97706", "D", "State Overrides"),
        "tier1_abstention": ("#059669", "P", "Abstention / Calibration"),
    }

    x_positions = list(range(len(all_lengths)))
    for suite, len_map in sorted(by_suite_len.items()):
        color, marker, label = palette.get(suite, ("#334155", "o", suite))
        xs, ys = [], []
        for idx, L in enumerate(all_lengths):
            if L in len_map:
                xs.append(idx)
                ys.append(float(np.mean(len_map[L])))
        ax.plot(xs, ys, marker=marker, linewidth=2.4, markersize=7, color=color, label=label)

    ax.set_xticks(x_positions)
    ax.set_xticklabels([format_tokens(L) for L in all_lengths], fontsize=10)
    ax.set_ylim(-3, 106)
    ax.set_xlabel("Context Length (Tokens)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Deterministic Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("SubQ Savant 1.4 — Effective Context Decay Curve (Tier 1 SSA Stress Tests)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _plot_ttft_scaling(results: list[EvalResult], out_path: Path) -> Path | None:
    ok = [r for r in results if r.status == "ok" and r.usage.ttft_sec > 0]
    if not ok:
        return None

    uncached = [r for r in ok if r.cache_phase != "warm"]
    warm = [r for r in ok if r.cache_phase == "warm"]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    if uncached:
        by_len: dict[int, list[float]] = defaultdict(list)
        for r in uncached:
            by_len[r.target_context_tokens].append(r.usage.ttft_sec)
        xs = sorted(by_len.keys())
        ys = [float(np.mean(by_len[x])) for x in xs]
        ax.plot(
            [x / 1_000_000 for x in xs],
            ys,
            marker="o",
            linewidth=2.5,
            markersize=7,
            color="#0F766E",
            label="Uncached Mean TTFT (s)",
        )
        # Linear reference line anchored at first and last point
        if len(xs) >= 2:
            ax.plot(
                [xs[0] / 1_000_000, xs[-1] / 1_000_000],
                [ys[0], ys[-1]],
                linestyle=":",
                linewidth=1.5,
                color="#64748B",
                label="Linear Reference",
            )

    if warm:
        ax.scatter(
            [r.target_context_tokens / 1_000_000 for r in warm],
            [r.usage.ttft_sec for r in warm],
            marker="*",
            s=170,
            color="#EA580C",
            zorder=5,
            label="Prompt-Cached Warm TTFT (s)",
        )

    ax.set_xlabel("Context Length (Millions of Tokens)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Time-to-First-Token (seconds)", fontsize=11, fontweight="bold")
    ax.set_title("SubQ Savant 1.4 — TTFT Latency Scaling & Prompt Cache Speedup", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _plot_niah_heatmap(results: list[EvalResult], out_path: Path) -> Path | None:
    niah = [r for r in results if r.status == "ok" and r.suite == "tier1_niah" and "depth_pct" in r.metadata]
    if not niah:
        return None

    lengths = sorted({r.target_context_tokens for r in niah})
    depths = sorted({int(r.metadata["depth_pct"]) for r in niah})
    grid = np.full((len(depths), len(lengths)), np.nan)

    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in niah:
        buckets[(int(r.metadata["depth_pct"]), r.target_context_tokens)].append(r.grade.score * 100.0)

    for i, d in enumerate(depths):
        for j, L in enumerate(lengths):
            if (d, L) in buckets:
                grid[i, j] = float(np.mean(buckets[(d, L)]))

    fig, ax = plt.subplots(figsize=(max(6.5, len(lengths) * 1.35), max(4.2, len(depths) * 0.85)), dpi=160)
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels([format_tokens(L) for L in lengths], fontsize=10)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels([f"{d}%" for d in depths], fontsize=10)
    ax.set_xlabel("Context Length", fontsize=11, fontweight="bold")
    ax.set_ylabel("Needle Depth", fontsize=11, fontweight="bold")
    ax.set_title("Multi-Depth NIAH Recall Heatmap (%)", fontsize=13, fontweight="bold", pad=12)

    for i in range(len(depths)):
        for j in range(len(lengths)):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=10)

    fig.colorbar(im, ax=ax, label="Score (%)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _plot_scorecard(scorecard: ScorecardReport, out_path: Path) -> Path:
    labels = [b.label for b in scorecard.buckets][::-1]
    earned = [b.earned_points for b in scorecard.buckets][::-1]
    weights = [b.weight for b in scorecard.buckets][::-1]
    pcts = [(e / w * 100.0) if w else 0.0 for e, w in zip(earned, weights)]

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    y = np.arange(len(labels))
    ax.barh(y, weights, color="#E2E8F0", height=0.58, label="Max Weight")
    bars = ax.barh(y, earned, color="#2563EB", height=0.58, label="Earned Points")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Points", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(weights) + 7)
    ax.set_title(
        f"100-Point Scorecard Breakdown — Total: {scorecard.total_points:.1f} / {scorecard.max_evaluated_points:.0f} ({scorecard.normalized_pct:.1f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    for bar, e, w, p in zip(bars, earned, weights, pcts):
        ax.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{e:.1f} / {w:.0f} ({p:.0f}%)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _img_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_reports(results: list[EvalResult], output_dir: Path) -> dict[str, Path]:
    """Generate PNG charts, `scorecard.json`, `report.md`, and standalone `report.html`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    scorecard = compute_scorecard(results)
    scorecard_path = output_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard.to_dict(), indent=2), encoding="utf-8")

    chart_paths: list[tuple[str, Path]] = []
    for title, fn, fname in [
        ("100-Point Scorecard", lambda p: _plot_scorecard(scorecard, p), "scorecard_breakdown.png"),
        ("Effective Context Decay Curve", lambda p: _plot_accuracy_vs_context(results, p), "accuracy_vs_context.png"),
        ("TTFT Latency Scaling & Cache", lambda p: _plot_ttft_scaling(results, p), "ttft_scaling.png"),
        ("NIAH Depth × Length Heatmap", lambda p: _plot_niah_heatmap(results, p), "niah_heatmap.png"),
    ]:
        out = charts_dir / fname
        created = fn(out)
        if created is not None:
            chart_paths.append((title, created))

    # --- Markdown Report ---
    md_lines = [
        "# SubQ Savant 1.4 — 4M Context Evaluation Report",
        "",
        f"- **Scorecard Total:** `{scorecard.total_points:.2f} / {scorecard.max_evaluated_points:.0f}` (`{scorecard.normalized_pct:.1f}%`)",
        f"- **Completed Cases:** `{scorecard.operational.get('completed_cases', 0)} / {scorecard.operational.get('total_cases', 0)}` (Pass Rate: `{scorecard.operational.get('overall_pass_rate', 0):.1%}`)",
        f"- **Total Spend:** `${scorecard.operational.get('total_cost_usd', 0):.4f}` | **Cost / Correct:** `${scorecard.operational.get('cost_per_correct_usd', 0):.4f}`",
        f"- **Prompt Tokens:** `{scorecard.operational.get('total_prompt_tokens', 0):,}` (Cached: `{scorecard.operational.get('total_cached_tokens', 0):,}`)",
        f"- **Reasoning Token Share:** `{scorecard.operational.get('reasoning_token_share', 0):.1%}` of completion tokens",
        "",
        "## 100-Point Scorecard",
        "",
        "| Category | Weight | Earned | Score | Cases Passed | Notes |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for b in scorecard.buckets:
        md_lines.append(
            f"| {b.label} | {b.weight:.0f} | {b.earned_points:.2f} | {b.normalized_score:.1%} | {b.passed_count}/{b.case_count} | {b.notes} |"
        )

    md_lines.extend(["", "## Charts", ""])
    for title, cpath in chart_paths:
        md_lines.append(f"### {title}")
        md_lines.append(f"![{title}](charts/{cpath.name})")
        md_lines.append("")

    md_lines.extend(
        [
            "## Case-by-Case Ledger",
            "",
            "| Case ID | Suite | Context | Effort | Status | Score | TTFT (s) | Reasoning Tok | Cost ($) | Notes |",
            "| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in results:
        status_str = "PASS" if (r.status == "ok" and r.grade.passed) else ("ERR" if r.status == "error" else "FAIL")
        note = r.error_message or r.grade.failure_reason or "OK"
        md_lines.append(
            f"| `{r.case_id}` | {r.suite} | {format_tokens(r.target_context_tokens)} | {r.reasoning_effort.value} | "
            f"**{status_str}** | {r.grade.score:.3f} | {r.usage.ttft_sec:.2f} | {r.usage.reasoning_tokens} | "
            f"${r.usage.total_cost_usd:.4f} | {note[:90]} |"
        )

    md_path = output_dir / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # --- Standalone Interactive HTML Dashboard ---
    chart_cards_html = "\n".join(
        f'<div class="card"><h3>{html.escape(title)}</h3><img src="{_img_to_data_uri(cpath)}" alt="{html.escape(title)}"/></div>'
        for title, cpath in chart_paths
    )
    bucket_rows_html = "\n".join(
        f"<tr><td><strong>{html.escape(b.label)}</strong></td><td>{b.weight:.0f}</td>"
        f"<td>{b.earned_points:.2f}</td><td>{b.normalized_score:.1%}</td>"
        f"<td>{b.passed_count}/{b.case_count}</td><td>{html.escape(b.notes)}</td></tr>"
        for b in scorecard.buckets
    )
    case_rows_html = "\n".join(
        f'<tr data-suite="{html.escape(r.suite)}" data-status="{"pass" if (r.status == "ok" and r.grade.passed) else "fail"}">'
        f"<td><code>{html.escape(r.case_id)}</code></td>"
        f"<td>{html.escape(r.suite)}</td>"
        f"<td>{format_tokens(r.target_context_tokens)}</td>"
        f"<td>{html.escape(r.reasoning_effort.value)}</td>"
        f'<td><span class="badge {"pass" if (r.status == "ok" and r.grade.passed) else "fail"}">'
        f'{"PASS" if (r.status == "ok" and r.grade.passed) else ("ERR" if r.status == "error" else "FAIL")}</span></td>'
        f"<td>{r.grade.score:.3f}</td>"
        f"<td>{r.usage.ttft_sec:.2f}s</td>"
        f"<td>{r.usage.cached_tokens:,}</td>"
        f"<td>{r.usage.reasoning_tokens:,}</td>"
        f"<td>${r.usage.total_cost_usd:.4f}</td>"
        f"<td>{html.escape((r.error_message or r.grade.failure_reason or 'OK')[:140])}</td>"
        f"</tr>"
        for r in results
    )

    ops = scorecard.operational
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SubQ Savant 1.4 — 4M Context Evaluation Dashboard</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --bad:#ef4444; --border:#334155; }}
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:28px 24px 64px; }}
  h1 {{ margin:0 0 6px; font-size:28px; }}
  .sub {{ color:var(--muted); margin-bottom:24px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:14px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi .lbl {{ font-size:12px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }}
  .kpi .val {{ font-size:26px; font-weight:700; margin-top:4px; color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(520px, 1fr)); gap:18px; margin-bottom:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  .card h3 {{ margin:0 0 12px; font-size:16px; }}
  .card img {{ width:100%; border-radius:8px; background:white; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-weight:700; font-size:11px; }}
  .badge.pass {{ background:rgba(34,197,94,0.18); color:var(--ok); }}
  .badge.fail {{ background:rgba(239,68,68,0.18); color:var(--bad); }}
  .controls {{ display:flex; gap:10px; margin-bottom:12px; flex-wrap:wrap; }}
  input, select {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>SubQ Savant 1.4 — 4M Context Evaluation Dashboard</h1>
  <div class="sub">Subquadratic Sparse Attention (SSA) Stress Suite • Real-World 4M Workflows • Operational Telemetry</div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">100-Point Scorecard</div><div class="val">{scorecard.total_points:.1f} / {scorecard.max_evaluated_points:.0f}</div></div>
    <div class="kpi"><div class="lbl">Normalized Score</div><div class="val">{scorecard.normalized_pct:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Pass Rate</div><div class="val">{ops.get('overall_pass_rate', 0):.1%}</div></div>
    <div class="kpi"><div class="lbl">Cost / Correct</div><div class="val">${ops.get('cost_per_correct_usd', 0):.4f}</div></div>
    <div class="kpi"><div class="lbl">Total Spend</div><div class="val">${ops.get('total_cost_usd', 0):.4f}</div></div>
    <div class="kpi"><div class="lbl">Reasoning Token Share</div><div class="val">{ops.get('reasoning_token_share', 0):.1%}</div></div>
  </div>

  <div class="card" style="margin-bottom:24px;">
    <h3>100-Point Scorecard Breakdown</h3>
    <table>
      <thead><tr><th>Category</th><th>Weight</th><th>Earned</th><th>Normalized</th><th>Passed</th><th>Notes</th></tr></thead>
      <tbody>{bucket_rows_html}</tbody>
    </table>
  </div>

  <div class="grid">{chart_cards_html}</div>

  <div class="card">
    <h3>Per-Case Telemetry & Grading Ledger</h3>
    <div class="controls">
      <input id="q" type="text" placeholder="Filter by case ID or suite..." oninput="filterRows()"/>
      <select id="st" onchange="filterRows()">
        <option value="all">All Statuses</option>
        <option value="pass">Pass Only</option>
        <option value="fail">Fail / Error Only</option>
      </select>
    </div>
    <div style="overflow-x:auto;">
      <table id="cases">
        <thead><tr><th>Case ID</th><th>Suite</th><th>Context</th><th>Effort</th><th>Status</th><th>Score</th><th>TTFT</th><th>Cached Tok</th><th>Reasoning Tok</th><th>Cost</th><th>Notes</th></tr></thead>
        <tbody>{case_rows_html}</tbody>
      </table>
    </div>
  </div>
</div>
<script>
function filterRows() {{
  const q = document.getElementById('q').value.toLowerCase();
  const st = document.getElementById('st').value;
  for (const tr of document.querySelectorAll('#cases tbody tr')) {{
    const txt = tr.innerText.toLowerCase();
    const rowSt = tr.getAttribute('data-status');
    const show = (!q || txt.includes(q)) && (st === 'all' || rowSt === st);
    tr.style.display = show ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""
    html_path = output_dir / "report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "scorecard_json": scorecard_path,
        "markdown": md_path,
        "html": html_path,
        "charts_dir": charts_dir,
    }
