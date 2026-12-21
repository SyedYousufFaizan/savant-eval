"""Tier 2C — Finance & Equity Research (100% Real Multi-Company SEC 10-K/10-Q + XBRL + Native PDF).

Tests:
  1. XBRL-Verified Multi-Company Gross Margin Reconciliation (±0.1% / ±0.05pp): reconciles audited
     FY2025 -> FY2026 GAAP Gross Margin change across AAPL and MSFT (spread in percentage points)
     buried inside 2.0M+ tokens of real 12-company SEC filings alongside Microsoft's real native
     FY2026 Annual Report PDF (`MSFT_ARS_*.pdf`).
  2. Real Year-over-Year Form 10-K Financial Diff: compares Microsoft's real FY2025 Form 10-K vs
     FY2026 Form 10-K (placed far apart at 15% and 85% depth) + attached MSFT ARS PDF, verifying
     exact audited XBRL figures (Revenue, R&D Expense, Net Income) verbatim across both years.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from savant_eval.config import (
    Attachment,
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.oracles import (
    compute_xbrl_gross_margin_delta,
    query_xbrl_ground_truth,
)
from savant_eval.corpora.real_packer import RealCorpusPacker, RealDocument
from savant_eval.token_utils import format_tokens


def _pick_real_sec_pdf(data_dir: Path, preferred_ticker: str = "MSFT") -> Path:
    mp = data_dir / "sec" / "pdfs" / "pdfs_manifest.json"
    if not mp.exists():
        raise FileNotFoundError(
            f"Native SEC PDF manifest missing: {mp}. Run `uv run savant-eval fetch pdfs` first."
        )
    pdfs = json.loads(mp.read_text(encoding="utf-8")).get("pdfs", [])
    # Prefer the compact ARS PDF (<1MB) for the target ticker so inline/Files upload is clean and fast
    for item in sorted(pdfs, key=lambda x: int(x.get("bytes", 99_999_999))):
        p = Path(item["path"])
        if p.exists() and str(item.get("ticker", "")).upper() == preferred_ticker.upper():
            return p
    for item in pdfs:
        p = Path(item["path"])
        if p.exists():
            return p
    raise FileNotFoundError(
        "No valid native SEC PDF files found in data/sec/pdfs/. Run `uv run savant-eval fetch pdfs`."
    )


def build_tier2_finance(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2C Finance & Equity Research benchmarks on 100% real SEC filings, XBRL, and PDF."""
    target_tokens = config.tier2_finance_tokens
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    sec_docs = packer.load_sec_documents()
    pdf_path = _pick_real_sec_pdf(config.data_dir, preferred_ticker="MSFT")

    # Compute exact audited GAAP Gross Margin deltas straight from official SEC XBRL JSON
    aapl_gm = compute_xbrl_gross_margin_delta(config.data_dir, "AAPL")
    msft_gm = compute_xbrl_gross_margin_delta(config.data_dir, "MSFT")
    expected_spread_pp = round(aapl_gm["delta_pp"] - msft_gm["delta_pp"], 2)

    # Locate the exact real 10-K filings for AAPL (latest) and MSFT (both FY2025 & FY2026)
    aapl_10ks = sorted(
        [d for d in sec_docs if d.metadata.get("ticker") == "AAPL" and d.metadata.get("form") == "10-K"],
        key=lambda d: str(d.metadata.get("filing_date", "")),
    )
    msft_10ks = sorted(
        [d for d in sec_docs if d.metadata.get("ticker") == "MSFT" and d.metadata.get("form") == "10-K"],
        key=lambda d: str(d.metadata.get("filing_date", "")),
    )
    if not aapl_10ks or len(msft_10ks) < 2:
        raise FileNotFoundError(
            "Need real AAPL 10-K and >=2 MSFT 10-Ks in data/sec/. Run `uv run savant-eval fetch sec`."
        )

    msft_prev_10k, msft_curr_10k = msft_10ks[-2], msft_10ks[-1]
    aapl_curr_10k = aapl_10ks[-1]

    # Anchor MSFT FY2025 10-K (15%), AAPL FY2026 10-K (52%), and MSFT FY2026 10-K (86%) inside real 12-company corpus
    anchors: list[RealDocument] = [msft_prev_10k, aapl_curr_10k, msft_curr_10k]
    positions = [0.15, 0.52, 0.86]
    # For very small mock/smoke token budgets, keep only the two latest 10-Ks needed for Task 1
    if sum(a.tokens for a in anchors) > int(target_tokens * 1.25):
        anchors = [aapl_curr_10k, msft_curr_10k]
        positions = [0.25, 0.75]

    corpus, meta = packer.pack(
        files=sec_docs,
        target_tokens=target_tokens,
        anchor_docs=anchors,
        anchor_positions=positions,
        seed_offset=2301,
        domain_hint="sec",
    )

    aapl_rev_m = f"{round(aapl_gm['curr_revenue'] / 1e6):,}"
    msft_rev_m = f"{round(msft_gm['curr_revenue'] / 1e6):,}"

    # --- Task 1: XBRL-Verified Multi-Company Gross Margin Delta Spread + Native SEC PDF ---
    yield EvalCase(
        case_id=f"t2_finance_reconcile_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_finance",
        tier=Tier.TIER2_FINANCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL XBRL Multi-Company Gross Margin Spread + Native SEC PDF ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="pdf",
                path=pdf_path,
                mime_type="application/pdf",
                label=f"Real SEC PDF ({pdf_path.name})",
            )
        ],
        system_prompt=(
            "You are an institutional equity research analyst. Reconcile exact audited GAAP figures "
            "from the real SEC Form 10-K filings above and the attached Microsoft Annual Report PDF. "
            'Return strictly JSON: `{"value": <float percentage-point spread rounded to 2 decimals>, '
            '"aapl_delta_pp": <float>, "msft_delta_pp": <float>, '
            '"citations": ["AAPL 10-K", "MSFT 10-K", ...], "explanation": "..."}`.'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nQUESTION:\n"
            f"1) From {aapl_curr_10k.label} (fiscal years ended {aapl_gm['prev_end']} and {aapl_gm['curr_end']}), "
            "compute Apple Inc.'s (AAPL) YoY GAAP Gross Margin change in percentage points "
            "(`GM_curr - GM_prev`, where `GM = (Total Net Sales - Total Cost of Sales) / Total Net Sales * 100`).\n"
            f"2) From {msft_curr_10k.label} and the attached Microsoft Annual Report PDF "
            f"(fiscal years ended {msft_gm['prev_end']} and {msft_gm['curr_end']}), compute Microsoft Corp.'s (MSFT) "
            "YoY GAAP Gross Margin change in percentage points.\n"
            "3) Return `value = (AAPL YoY GM change in pp) - (MSFT YoY GM change in pp)` rounded to 2 decimal places, "
            "and cite each company's latest audited total annual revenue (in $ millions) and Form 10-K filing."
        ),
        response_format={"type": "json_object"},
        grader_type="numeric_reconciliation",
        expected={
            "expected_value": expected_spread_pp,
            "rel_tolerance": 0.01,
            "abs_tolerance": 0.06,
            "required_citations": ["AAPL", "MSFT", aapl_rev_m, msft_rev_m],
        },
        metadata={
            "subtask": "xbrl_gross_margin_spread",
            "aapl_gm": aapl_gm,
            "msft_gm": msft_gm,
            "pdf_attached": str(pdf_path),
            **meta,
        },
    )

    # --- Task 2: Real Year-over-Year Form 10-K Financial Diff (MSFT FY2025 vs FY2026) ---
    msft_rev_series = query_xbrl_ground_truth(config.data_dir, "MSFT", "revenue", form="10-K", limit=2)
    msft_rd_series = query_xbrl_ground_truth(config.data_dir, "MSFT", "rd_expense", form="10-K", limit=2)
    msft_ni_series = query_xbrl_ground_truth(config.data_dir, "MSFT", "net_income", form="10-K", limit=2)

    required_yoy_subs = [
        f"{round(msft_rev_series[-2].val / 1e6):,}",
        f"{round(msft_rev_series[-1].val / 1e6):,}",
        f"{round(msft_rd_series[-2].val / 1e6):,}",
        f"{round(msft_rd_series[-1].val / 1e6):,}",
        f"{round(msft_ni_series[-2].val / 1e6):,}",
        f"{round(msft_ni_series[-1].val / 1e6):,}",
    ]

    yield EvalCase(
        case_id=f"t2_finance_yoydiff_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_finance",
        tier=Tier.TIER2_FINANCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL Year-over-Year 10-K Diff (MSFT FY2025 vs FY2026, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="pdf",
                path=pdf_path,
                mime_type="application/pdf",
                label=f"Real SEC PDF ({pdf_path.name})",
            )
        ],
        system_prompt=(
            "Compare Microsoft's real FY2025 and FY2026 Form 10-K filings (and attached Annual Report PDF) "
            "strictly from the provided documents. Report exact audited numbers in millions (comma-formatted) "
            "for both years and summarize key operational/risk-factor shifts between the two filings."
        ),
        user_prompt=(
            f"{corpus}\n\n---\nQUESTION:\n"
            f"Compare Microsoft Corp.'s Form 10-K for fiscal year ended {msft_rev_series[-2].end} "
            f"against its Form 10-K for fiscal year ended {msft_rev_series[-1].end}. "
            "State the exact audited figures (in $ millions, comma-formatted) for both fiscal years for:\n"
            "  1. Total Revenue\n"
            "  2. Research and Development Expense\n"
            "  3. Net Income\n"
            "Also concisely note major changes in AI/cloud capital intensity or risk disclosures between the two filings."
        ),
        grader_type="exact_substrings",
        expected={"substrings": required_yoy_subs},
        metadata={
            "subtask": "real_yoy_10k_diff",
            "msft_prev_filing": msft_prev_10k.label,
            "msft_curr_filing": msft_curr_10k.label,
            **meta,
        },
    )
