"""Tier 2C — Finance & Equity Research (Multi-Year 10-K/10-Q + Native PDF Exhibit).

Tests:
  1. Multi-Period Reconciliation (±0.1% numeric accuracy): reconciles FY2024 vs FY2025 Non-GAAP
     Gross Margin across distant text filings + an attached native PDF financial exhibit table,
     adjusting for a Note 14 GPU depreciation reclassification.
  2. Footnote Accounting Policy Drift (FY2021 -> FY2025): tracks subtle revenue-recognition &
     non-GAAP definition changes scattered across 5 annual filings.
"""

from __future__ import annotations

from collections.abc import Iterator

from savant_eval.config import (
    Attachment,
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.corpora.multimodal import generate_financial_summary_pdf
from savant_eval.token_utils import format_tokens


def build_tier2_finance(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2C Finance & Equity Research benchmarks (including native PDF attachment)."""
    target_tokens = config.tier2_finance_tokens
    effort = config.efforts[0]
    sec_dir = config.data_dir / "sec"
    pdf_path = generate_financial_summary_pdf(config.data_dir / "multimodal")

    # Exact math for Task 1:
    # From FY2024 10-K: Revenue = $1,174.0M, GAAP COGS = $305.2M, SBC in COGS = $24.7M
    #   -> FY2024 Non-GAAP Gross Profit = 1174.0 - (305.2 - 24.7) = 893.5M -> 76.1073%
    # From FY2025 Exhibit 99.1 PDF + FY2025 10-K:
    #   Revenue = $1,462.0M, GAAP COGS = $358.2M, SBC in COGS = $36.6M
    #   Note 14: $19.4M GPU depreciation reclassified FROM R&D INTO COGS in FY2025.
    #   On a like-for-like (FY2024-consistent) basis, removing the $19.4M reclassification from FY2025 COGS:
    #   FY2025 Adjusted Non-GAAP COGS = 358.2 - 36.6 - 19.4 = $302.2M
    #   FY2025 Like-for-Like Non-GAAP Gross Profit = 1462.0 - 302.2 = $1,159.8M -> 79.3297%
    #   YoY Like-for-Like Margin Expansion = 79.3297% - 76.1073% = +3.2224 percentage points (+322.2 bps)!
    expected_delta_pp = 3.22

    insertions = [
        InsertionPoint(
            depth=0.11,
            label="fy2021_note2",
            text=(
                "=== HELION SYSTEMS CORP | FY2021 FORM 10-K | NOTE 2 (REVENUE RECOGNITION) ===\n"
                "Multi-year enterprise software licenses with bundled on-premise deployment were recognized "
                "30% upfront upon license key delivery and 70% ratably over the subscription term. "
                "Non-GAAP Gross Margin excluded stock-based compensation only."
            ),
        ),
        InsertionPoint(
            depth=0.38,
            label="fy2023_10k",
            text=(
                "=== HELION SYSTEMS CORP | FY2023 FORM 10-K | NOTE 2 & ITEM 7 ===\n"
                "FY2023 Total Revenue: $931.0M | Cost of Revenue: $251.4M | SBC in COGS: $18.6M.\n"
                "Policy Update (FY2023): Transitioned entirely to cloud SaaS delivery; revenue is recognized "
                "100% ratably over the contract period with zero upfront license component."
            ),
        ),
        InsertionPoint(
            depth=0.64,
            label="fy2024_10k",
            text=(
                "=== HELION SYSTEMS CORP | FY2024 FORM 10-K | ITEM 7 TABLE 4 ===\n"
                "FY2024 Total Revenue: $1,174.0M (Subscription $1,045.0M + Services $129.0M).\n"
                "FY2024 Cost of Revenue: $305.2M (includes $24.7M Stock-Based Compensation).\n"
                "FY2024 Reported Non-GAAP Gross Margin: 76.11%.\n"
                "Note: Inference GPU cluster depreciation remained classified under Research & Development."
            ),
        ),
        InsertionPoint(
            depth=0.89,
            label="fy2025_earnings_call",
            text=(
                "=== HELION SYSTEMS CORP | Q4 FY2025 EARNINGS CALL TRANSCRIPT ===\n"
                "CFO Remarks: 'Please refer to attached Exhibit 99.1 PDF for our consolidated FY2025 "
                "operating summary and Note 14 regarding the $19.4M GPU depreciation reclassification "
                "into Cost of Revenue. Analysts comparing FY2025 to FY2024 on a like-for-like basis "
                "should exclude that $19.4M reclassification from FY2025 COGS.'"
            ),
        ),
    ]

    builder = HaystackBuilder(seed=config.seed + 2301, real_corpus_dir=sec_dir if sec_dir.exists() else None)
    corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions, mix_real_ratio=0.80)

    yield EvalCase(
        case_id=f"t2_finance_reconcile_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_finance",
        tier=Tier.TIER2_FINANCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Multi-Period Margin Reconciliation + Native PDF Exhibit ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="pdf",
                path=pdf_path,
                mime_type="application/pdf",
                label="Helion FY2025 Exhibit 99.1 PDF",
            )
        ],
        system_prompt=(
            "You are an institutional equity research analyst. Reconcile exact figures across the "
            "multi-year SEC filings AND the attached Exhibit 99.1 PDF. "
            'Return strictly JSON: `{"value": <float percentage points to 2 decimals>, '
            '"citations": ["FY2024 Form 10-K", "Exhibit 99.1", "Note 14"], "explanation": "..."}`.'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nQUESTION:\n"
            "Compute Helion Systems Corp.'s YoY like-for-like Non-GAAP Gross Margin expansion "
            "(in percentage points, e.g. `3.22`) from FY2024 to FY2025, removing the FY2025 Note 14 "
            "GPU depreciation reclassification from FY2025 COGS so both years are strictly comparable. "
            "Cite the exact filings and footnote sources."
        ),
        response_format={"type": "json_object"},
        grader_type="numeric_reconciliation",
        expected={
            "expected_value": expected_delta_pp,
            "rel_tolerance": 0.005,
            "abs_tolerance": 0.03,
            "required_citations": ["FY2024", "Exhibit 99.1", "Note 14", "19.4"],
        },
        metadata={"subtask": "margin_reconciliation", "pdf_attached": str(pdf_path), **meta},
    )

    yield EvalCase(
        case_id=f"t2_finance_drift_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_finance",
        tier=Tier.TIER2_FINANCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Footnote Accounting Policy Drift FY2021-FY2025 ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="pdf",
                path=pdf_path,
                mime_type="application/pdf",
                label="Helion FY2025 Exhibit 99.1 PDF",
            )
        ],
        system_prompt=(
            "Track all accounting policy changes across FY2021 through FY2025 from the filings and "
            "attached Exhibit 99.1 PDF. Cite exact years, percentages, and dollar reclassifications."
        ),
        user_prompt=(
            f"{corpus}\n\n---\nQUESTION:\n"
            "Summarize how Helion Systems Corp.'s revenue-recognition policy and Cost of Revenue "
            "classifications changed between FY2021, FY2023, and FY2025."
        ),
        grader_type="exact_substrings",
        expected={
            "substrings": ["30%", "100% ratably", "19.4", "Note 14"],
        },
        metadata={"subtask": "accounting_drift", **meta},
    )
