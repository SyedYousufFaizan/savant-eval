"""Programmatic multimodal asset generator (high-DPI PNG charts & PDF tables) for Tier 2E/2C.

Generates deterministic, high-contrast images with exact ground-truth numeric values so
Multimodal Cross-Referencing can test whether visual tokens participate cleanly in SSA
sparse routing alongside 1.5M+ tokens of plain text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ChartSpec:
    image_path: Path
    region: str
    q3_throughput_rps: int
    q3_p99_ms: float
    q3_unit_cost_usd: float


def generate_telemetry_chart(output_dir: Path, seed: int = 42) -> ChartSpec:
    """Render a crisp quarterly cluster telemetry chart with exact labeled data values."""
    output_dir.mkdir(parents=True, exist_ok=True)
    img_path = output_dir / "cluster_telemetry_q3.png"

    regions = ["us-east-1", "eu-west-3", "ap-south-2", "ca-central-1"]
    throughput = [42_800, 61_450, 38_920, 29_340]
    p99_ms = [18.4, 24.7, 31.2, 15.9]
    unit_cost = [0.042, 0.037, 0.051, 0.046]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    colors = ["#2563EB", "#0F766E", "#D97706", "#7C3AED"]
    bars1 = ax1.bar(regions, throughput, color=colors, width=0.55)
    ax1.set_title("Q3 Sustained Throughput (req/s) by Region", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Requests / sec", fontsize=10)
    ax1.set_ylim(0, 74_000)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, throughput):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1400,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    bars2 = ax2.bar(regions, p99_ms, color=colors, width=0.55)
    ax2.set_title("Q3 p99 Inference Latency (ms) & Unit Cost", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("p99 Latency (ms)", fontsize=10)
    ax2.set_ylim(0, 42)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, lat, cost in zip(bars2, p99_ms, unit_cost):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            lat + 0.9,
            f"{lat:.1f} ms\n(${cost:.3f}/1K)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Atlas Cluster Telemetry Snapshot — Revision REV-2026-Q3B",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(img_path, dpi=160)
    plt.close(fig)

    return ChartSpec(
        image_path=img_path,
        region="eu-west-3",
        q3_throughput_rps=61_450,
        q3_p99_ms=24.7,
        q3_unit_cost_usd=0.037,
    )


def generate_financial_summary_pdf(output_dir: Path) -> Path:
    """Render a clean 1-page PDF financial summary table using matplotlib's native PDF backend."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "helion_fy2025_exhibit_table.pdf"

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axis("off")
    ax.set_title(
        "Helion Systems Corp. — FY2025 Consolidated Operating Summary (Exhibit 99.1)",
        fontsize=12,
        fontweight="bold",
        pad=16,
    )

    columns = ["Metric ($M)", "FY2023", "FY2024", "FY2025"]
    rows = [
        ["Subscription Revenue", "$812.4", "$1,045.0", "$1,320.6"],
        ["Professional Services", "$118.6", "$129.0", "$141.4"],
        ["Total Revenue", "$931.0", "$1,174.0", "$1,462.0"],
        ["Cost of Revenue", "$251.4", "$305.2", "$358.2"],
        ["Gross Profit", "$679.6", "$868.8", "$1,103.8"],
        ["GAAP Gross Margin (%)", "73.00%", "74.00%", "75.50%"],
        ["Stock-Based Comp in COGS", "$18.6", "$24.7", "$36.6"],
        ["Non-GAAP Gross Margin (%)", "75.00%", "76.11%", "78.00%"],
    ]

    table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.7)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F8FAFC")

    fig.text(
        0.5,
        0.08,
        "Note 14 (Accounting Policy Update): Effective FY2025 Q1, cloud GPU depreciation for inference "
        "hosting ($19.4M) was reclassified from R&D into Cost of Revenue. Prior periods not restated.",
        ha="center",
        fontsize=8.5,
        style="italic",
        wrap=True,
    )
    plt.tight_layout()
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path
