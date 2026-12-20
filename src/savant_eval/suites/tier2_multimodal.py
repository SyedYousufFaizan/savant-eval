"""Tier 2E — Multimodal Cross-Referencing (Embedded Chart PNG + Constraint 1.5M Tokens Away).

Verifies that visual image tokens actually participate cleanly in SubQ Savant 1.4's
Subquadratic Sparse Attention routing rather than getting drowned out by 1.5M tokens of text.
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
from savant_eval.corpora.multimodal import generate_telemetry_chart
from savant_eval.token_utils import format_tokens


def build_tier2_multimodal(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2E Multimodal Image + Ultra-Long Text Cross-Reference benchmark."""
    target_tokens = config.tier2_multimodal_tokens
    effort = config.efforts[0]
    chart = generate_telemetry_chart(config.data_dir / "multimodal", seed=config.seed)

    # Exact joint calculation combining IMAGE values + 85%-depth TEXT constraint:
    # From PNG image (eu-west-3):
    #   Throughput = 61,450 req/s
    #   Unit Cost  = $0.037 per 1,000 requests
    #   -> Requests per hour = 61,450 * 3,600 = 221,220,000 req/hr = 221,220 thousands/hr
    #   -> Base hourly cost  = 221,220 * $0.037 = $8,185.14 / hr
    # From text constraint buried at 85% depth (~1.28M tokens away):
    #   For Revision REV-2026-Q3B, region `eu-west-3` incurs a sovereign carbon surcharge of +14.5%
    #   and peak-hour SLA multiplier of 1.25x (applied multiplicatively: base * 1.145 * 1.25).
    #   -> Final billable peak hourly cost = 8185.14 * 1.145 * 1.25 = $11,714.981625 -> $11,714.98
    base_hourly = (chart.q3_throughput_rps * 3600 / 1000.0) * chart.q3_unit_cost_usd
    expected_billable = round(base_hourly * 1.145 * 1.25, 2)

    insertions = [
        InsertionPoint(
            depth=0.85,
            label="billing_multiplier_rule",
            text=(
                "=== SOVEREIGN BILLING SCHEDULE (ACTIVE) | REF: REV-2026-Q3B ===\n"
                "For any telemetry snapshot tagged `REV-2026-Q3B`, compute the Peak Hourly Billable Cost "
                "for region `eu-west-3` as follows:\n"
                "  1. Base Hourly Cost = (Sustained Throughput req/s × 3,600 / 1,000) × Unit Cost ($/1K)\n"
                "  2. Apply regional sovereign carbon surcharge for `eu-west-3`: +14.5% (× 1.145)\n"
                "  3. Apply peak-hour SLA multiplier for `eu-west-3`: × 1.25\n"
                "  4. Peak Hourly Billable Cost = Base Hourly Cost × 1.145 × 1.25 (rounded to 2 decimals)."
            ),
        ),
        # Near-miss distractor at 15% depth for another revision!
        InsertionPoint(
            depth=0.15,
            label="distractor_schedule",
            text=(
                "=== SOVEREIGN BILLING SCHEDULE (RETIRED) | REF: REV-2025-Q1A ===\n"
                "Legacy surcharge for `eu-west-3` under REV-2025-Q1A was +8.0% with peak multiplier 1.10x."
            ),
        ),
    ]
    builder = HaystackBuilder(seed=config.seed + 2501, real_corpus_dir=config.data_dir)
    corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions, mix_real_ratio=0.80)

    yield EvalCase(
        case_id=f"t2_multimodal_xref_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_multimodal",
        tier=Tier.TIER2_MULTIMODAL,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Multimodal Chart + Text Cross-Reference ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="image",
                path=chart.image_path,
                mime_type="image/png",
                label="Atlas Cluster Telemetry Q3 Chart",
            )
        ],
        system_prompt=(
            "You are a cloud FinOps engineer. Combine exact numbers read from the attached telemetry "
            "chart image with the matching active billing schedule located inside the long text archive. "
            'Return strictly JSON: `{"value": <float USD to 2 decimals>, "citations": [...], "explanation": "..."}`.'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nQUESTION:\n"
            "Look at the attached Atlas Cluster Telemetry chart. Using its revision tag and the "
            "Sustained Throughput and Unit Cost for `eu-west-3`, locate the matching active billing "
            "schedule in the archive above and compute the exact Peak Hourly Billable Cost in USD."
        ),
        response_format={"type": "json_object"},
        grader_type="numeric_reconciliation",
        expected={
            "expected_value": expected_billable,
            "rel_tolerance": 0.002,
            "abs_tolerance": 1.0,
            "required_citations": ["REV-2026-Q3B", "eu-west-3", "61,450"],
        },
        metadata={"image_path": str(chart.image_path), "expected_usd": expected_billable, **meta},
    )
