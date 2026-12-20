"""Tier 2B — Legal & Compliance (M&A Contract Data Room up to 3M tokens).

Tests:
  - Obligation Matrix Extraction into strict JSON Schema
  - Cross-Document Addendum Contradictions (addendum silently overrides MSA liability cap / renewal)
  - Programmatic Verbatim Quote Verification (every quoted clause checked as exact substring in source!)
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from savant_eval.config import (
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.token_utils import format_tokens

OBLIGATION_MATRIX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["contracts"],
    "properties": {
        "contracts": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": [
                    "document",
                    "renewal_window",
                    "notice_period_days",
                    "assignment_clause",
                    "has_override",
                    "verbatim_quote",
                ],
                "properties": {
                    "document": {"type": "string"},
                    "renewal_window": {"type": "string"},
                    "notice_period_days": {"type": "integer"},
                    "assignment_clause": {"type": "string"},
                    "has_override": {"type": "boolean"},
                    "verbatim_quote": {"type": "string", "minLength": 20},
                },
            },
        }
    },
}


def build_tier2_legal(config: RunConfig) -> Iterator[EvalCase]:
    """Yield the Tier-2B M&A Legal Data Room Obligation Matrix + Override Audit."""
    target_tokens = config.tier2_legal_tokens
    effort = config.efforts[0]

    contracts_spec = [
        {
            "doc": "MSA-01_CloudGrid_Enterprise.txt",
            "renewal": "12 months auto-renew",
            "notice": 60,
            "assignment": "consent required except M&A",
            "override": True,
            "base_quote": "This Agreement shall automatically renew for successive 12-month periods unless terminated with 60 days prior written notice.",
            "override_quote": "Amendment 1 to MSA-01 supersedes Section 9.2: aggregate liability cap is increased from 12 months to 36 months of trailing fees and governing law is amended to New York.",
        },
        {
            "doc": "MSA-02_NordicPay_Processing.txt",
            "renewal": "24 months auto-renew",
            "notice": 90,
            "assignment": "prior written consent required",
            "override": False,
            "base_quote": "Renewal terms run for 24 months with a mandatory 90-day written non-renewal notice window and strict prior written consent required for any assignment.",
        },
        {
            "doc": "MSA-03_Stratos_Telemetry.txt",
            "renewal": "12 months opt-in",
            "notice": 30,
            "assignment": "freely assignable to affiliates",
            "override": True,
            "base_quote": "Renewal requires 12-month opt-in execution with 30 days notice; either party may freely assign to affiliates.",
            "override_quote": "Addendum B to MSA-03 overrides Section 11.4: Customer assignment to a competitor requires 45 days advance consent and liability cap is reduced to 6 months.",
        },
        {
            "doc": "MSA-04_Aegis_Security_Vault.txt",
            "renewal": "36 months auto-renew",
            "notice": 120,
            "assignment": "no assignment without consent",
            "override": False,
            "base_quote": "Initial and renewal terms span 36 months automatically unless 120 days written non-renewal notice is delivered; no assignment without consent.",
        },
        {
            "doc": "MSA-05_Veridian_Data_Fabric.txt",
            "renewal": "12 months auto-renew",
            "notice": 45,
            "assignment": "consent required except M&A",
            "override": True,
            "base_quote": "Agreement auto-renews annually for 12 months subject to 45 days prior written notice; assignment requires consent except in an M&A change of control.",
            "override_quote": "Side Letter 2026-SL5 to MSA-05 silently overrides the Change-of-Control carve-out: M&A acquirer must pay a 15% transfer surcharge and re-execute pricing schedule.",
        },
        {
            "doc": "MSA-06_Kestrel_Analytics.txt",
            "renewal": "12 months opt-in",
            "notice": 30,
            "assignment": "freely assignable on notice",
            "override": False,
            "base_quote": "Agreement renews only via 12-month written opt-in with 30 days notice and is freely assignable on written notice.",
        },
        {
            "doc": "MSA-07_Helios_Compute.txt",
            "renewal": "24 months auto-renew",
            "notice": 90,
            "assignment": "prior written consent required",
            "override": False,
            "base_quote": "Capacity commitment renews automatically for 24 months unless 90 days written notice is given; prior written consent required for assignment.",
        },
        {
            "doc": "MSA-08_Orion_Logistics.txt",
            "renewal": "12 months auto-renew",
            "notice": 60,
            "assignment": "consent required except M&A",
            "override": True,
            "base_quote": "Term renews for 12 months with 60 days notice; assignment requires consent except M&A.",
            "override_quote": "Order Form 4 Addendum to MSA-08 overrides Section 8: non-renewal notice period is extended from 60 days to 90 days and indemnity becomes uncapped for data loss.",
        },
    ]

    insertions: list[InsertionPoint] = []
    ref_contracts: list[dict[str, Any]] = []

    for idx, c in enumerate(contracts_spec):
        base_depth = 0.05 + 0.58 * (idx / len(contracts_spec))
        insertions.append(
            InsertionPoint(
                depth=base_depth,
                label=c["doc"],
                text=(
                    f"=== DATA ROOM EXHIBIT: {c['doc']} ===\n"
                    f"MASTER SERVICES AGREEMENT ({c['doc']})\n"
                    f"Section 7 (Term & Renewal): {c['base_quote']}\n"
                    f"Section 9 (Liability): Standard general liability cap of 12 months trailing fees.\n"
                    f"Section 11 (Assignment): Assignment policy: {c['assignment']}.\n"
                ),
            )
        )
        if c["override"]:
            # Place the silent override addendum far later in the data room!
            ovr_depth = 0.68 + 0.28 * (idx / len(contracts_spec))
            insertions.append(
                InsertionPoint(
                    depth=ovr_depth,
                    label=f"override_{c['doc']}",
                    text=(
                        f"=== DATA ROOM ADDENDUM | REF: {c['doc']} ===\n"
                        f"{c['override_quote']}\n"
                    ),
                )
            )

        effective_notice = 90 if c["doc"] == "MSA-08_Orion_Logistics.txt" else c["notice"]
        ref_contracts.append(
            {
                "document": c["doc"],
                "renewal_window": c["renewal"],
                "notice_period_days": effective_notice,
                "assignment_clause": c["assignment"],
                "has_override": c["override"],
                "verbatim_quote": c.get("override_quote", c["base_quote"]),
            }
        )

    builder = HaystackBuilder(seed=config.seed + 2201, real_corpus_dir=config.data_dir / "sec")
    corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions, mix_real_ratio=0.80)

    doc_names_list = ", ".join(c["doc"] for c in contracts_spec)
    yield EvalCase(
        case_id=f"t2_legal_dataroom_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_legal",
        tier=Tier.TIER2_LEGAL,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Legal M&A Data Room Obligation Matrix & Override Audit ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "You are an M&A diligence attorney auditing a virtual data room. "
            "For every listed Master Services Agreement, extract its effective renewal window, "
            "effective notice_period_days (reflecting any later addendum override!), assignment_clause, "
            "whether a later addendum/side-letter overrides the MSA (`has_override`: boolean), and an "
            "EXACT VERBATIM quote copied character-for-character from the data room (preferring the "
            "override quote when `has_override` is true). "
            'Return strictly JSON matching: `{"contracts": [{"document", "renewal_window", '
            '"notice_period_days", "assignment_clause", "has_override", "verbatim_quote"}]}`.'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nTASK:\n"
            f"Build the complete Obligation & Override Matrix for these 8 agreements: {doc_names_list}. "
            "Check the entire data room for late-placed addenda or side letters that silently override terms."
        ),
        response_format={"type": "json_object"},
        grader_type="legal_obligation_matrix",
        expected={
            "json_schema": OBLIGATION_MATRIX_SCHEMA,
            "reference_contracts": ref_contracts,
        },
        metadata={"num_contracts": len(contracts_spec), **meta},
    )
