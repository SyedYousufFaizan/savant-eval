"""Tier 2B — Legal & Compliance (100% Real SEC Exhibit-10 Material Contracts + 10-K Disclosures).

Tests:
  - Structured JSON Schema extraction over genuine SEC EDGAR Exhibit-10 material agreements
    (credit agreements, equity/executive agreements, amendments, restatements) buried across
    1.5M-2.0M tokens of real SEC contracts and 10-K filings.
  - Programmatic extraction & verification of governing-law jurisdiction, amendment/restatement
    status, ticker/exhibit classification, and character-for-character verbatim quote verification
    against the unmodified real Exhibit-10 filing text.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from savant_eval.config import (
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.real_packer import RealCorpusPacker, RealDocument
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
                    "ticker",
                    "exhibit_type",
                    "governing_law",
                    "is_amendment_or_restated",
                    "verbatim_quote",
                ],
                "properties": {
                    "document": {"type": "string"},
                    "ticker": {"type": "string"},
                    "exhibit_type": {"type": "string"},
                    "governing_law": {"type": "string"},
                    "is_amendment_or_restated": {"type": "boolean"},
                    "verbatim_quote": {"type": "string", "minLength": 20},
                },
            },
        }
    },
}

_GOVERNING_LAW_RE = re.compile(
    r"(?:governed by|construed in accordance with|laws of the State of)\s+"
    r"(?:the\s+)?(?:internal\s+)?(?:laws\s+of\s+)?(?:the\s+State\s+of\s+)?"
    r"(Delaware|California|New York|Washington|Texas|Massachusetts|Nevada|Illinois|Oregon|Virginia)",
    flags=re.IGNORECASE,
)


def _extract_contract_oracle_facts(doc: RealDocument) -> dict[str, Any] | None:
    """Deterministically verify governing law, amendment status, and a verbatim clause in a real EX-10 file."""
    text = doc.read_text()
    m = _GOVERNING_LAW_RE.search(text)
    if not m:
        return None
    gov_state = m.group(1).title()
    # Extract a clean verbatim window surrounding the governing-law clause (exact substring in `text`)
    start = max(0, m.start() - 40)
    end = min(len(text), m.end() + 90)
    snippet = text[start:end].strip()
    if "\n" in snippet:
        # Keep the single longest clean line containing the governing law state
        for line in snippet.splitlines():
            if gov_state.lower() in line.lower() and len(line.strip()) >= 25:
                snippet = line.strip()
                break

    low = text.lower()
    is_amend = any(
        kw in low
        for kw in ("amendment", "amended and restated", "restated", "supplemental", "addendum")
    )
    return {
        "document": doc.label,
        "ticker": str(doc.metadata.get("ticker", "")).upper(),
        "exhibit_type": str(doc.metadata.get("exhibit_type", "")),
        "governing_law": gov_state,
        "is_amendment_or_restated": is_amend,
        "verbatim_quote": snippet,
    }


def build_tier2_legal(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2B Legal Diligence Matrix over 100% real SEC Exhibit-10 contracts + 10-K filings."""
    target_tokens = config.tier2_legal_tokens
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    contract_docs = packer.load_contract_documents()
    sec_docs = packer.load_sec_documents()

    # Select up to 8 diverse real Exhibit-10 contracts with programmatically verified governing law
    selected_anchors: list[RealDocument] = []
    ref_contracts: list[dict[str, Any]] = []
    seen_tickers: dict[str, int] = {}
    max_contracts = 8 if target_tokens >= 150_000 else 3

    for d in sorted(contract_docs, key=lambda x: (x.tokens, x.label)):
        if len(selected_anchors) >= max_contracts:
            break
        tk = str(d.metadata.get("ticker", "")).upper()
        if seen_tickers.get(tk, 0) >= 2:
            continue
        facts = _extract_contract_oracle_facts(d)
        if not facts:
            continue
        if sum(a.tokens for a in selected_anchors) + d.tokens > int(target_tokens * 0.70) and len(selected_anchors) >= 2:
            continue
        selected_anchors.append(d)
        ref_contracts.append(facts)
        seen_tickers[tk] = seen_tickers.get(tk, 0) + 1

    if len(selected_anchors) < 2:
        raise FileNotFoundError(
            "Insufficient verified SEC Exhibit-10 contracts in data/sec/contracts/. "
            "Run `uv run savant-eval fetch contracts` first."
        )

    anchor_positions = [
        0.05 + 0.90 * (i / max(1, len(selected_anchors) - 1)) for i in range(len(selected_anchors))
    ]
    # Background = remaining real Exhibit-10 contracts FIRST, then real SEC 10-K/10-Q filings to reach target_tokens
    anchor_labels = {d.label for d in selected_anchors}
    bg_pool = [d for d in contract_docs if d.label not in anchor_labels] + sec_docs
    corpus, meta = packer.pack(
        files=bg_pool,
        target_tokens=target_tokens,
        anchor_docs=selected_anchors,
        anchor_positions=anchor_positions,
        seed_offset=2201,
        domain_hint="contracts",
    )

    doc_names_list = ", ".join(r["document"] for r in ref_contracts)
    yield EvalCase(
        case_id=f"t2_legal_dataroom_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_legal",
        tier=Tier.TIER2_LEGAL,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL SEC Exhibit-10 Material Contract Audit ({len(ref_contracts)} Contracts, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "You are an M&A diligence attorney auditing a virtual data room of real SEC EDGAR "
            "Exhibit-10 material contracts and 10-K disclosures. For every listed Exhibit-10 contract, "
            "extract its `document` filename, company `ticker`, `exhibit_type` (e.g., `EX-10.1`), "
            "`governing_law` US state name (e.g., `Delaware`, `California`, `New York`, `Washington`), "
            "whether the contract is or references an amendment/restatement (`is_amendment_or_restated`: boolean), "
            "and an EXACT VERBATIM quote (at least 20 characters, copied character-for-character from that "
            "contract's governing-law clause or material obligation text). "
            'Return strictly JSON: `{"contracts": [{"document", "ticker", "exhibit_type", '
            '"governing_law", "is_amendment_or_restated", "verbatim_quote"}]}`.'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nTASK:\n"
            f"Build the structured Diligence Matrix for these {len(ref_contracts)} real SEC Exhibit-10 "
            f"material contracts buried in the data room above: {doc_names_list}.\n"
            "Verify every governing-law state and copy every `verbatim_quote` character-for-character "
            "from the corresponding contract text."
        ),
        response_format={"type": "json_object"},
        grader_type="legal_obligation_matrix",
        expected={
            "json_schema": OBLIGATION_MATRIX_SCHEMA,
            "reference_contracts": ref_contracts,
        },
        metadata={"num_contracts": len(ref_contracts), **meta},
    )
