"""Tier 2D — Scientific & Medical Literature Synthesis (100% Real Unchopped arXiv Papers).

Tests:
  - Structured Meta-Table extraction across 40 real unchopped arXiv papers buried inside
    1.5M-3.0M tokens of real ML/long-context literature (`data/arxiv/`), explicitly measuring
    `middle_third_coverage` to expose sparse-attention middle-dropping.
  - Programmatic verification of exact `arxiv_id`, publication `year`, `first_author`,
    regex-confirmed benchmark mentions (`benchmarks`), and exact verbatim quotes verified
    character-for-character against the unmodified paper texts.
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
from savant_eval.corpora.oracles import build_arxiv_ground_truth
from savant_eval.corpora.real_packer import RealCorpusPacker, RealDocument
from savant_eval.token_utils import format_tokens


def build_tier2_science(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2D Scientific Literature Synthesis benchmark on 100% real unchopped arXiv papers."""
    target_tokens = config.tier2_science_tokens
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    arxiv_docs = packer.load_arxiv_documents()
    doc_by_id = {d.label: d for d in arxiv_docs}
    oracle_rows = build_arxiv_ground_truth(config.data_dir)
    oracle_by_id = {r["arxiv_id"]: r for r in oracle_rows}

    if target_tokens >= 600_000:
        n_papers = 40
    elif target_tokens >= 200_000:
        n_papers = 16
    else:
        n_papers = 4

    # Prefer real papers with rich metadata: valid year, first_author, >=1 verified benchmark, and non-trivial text
    ranked_candidates = sorted(
        [
            r
            for r in oracle_rows
            if r["arxiv_id"] in doc_by_id
            and r.get("year")
            and r.get("first_author")
            and doc_by_id[r["arxiv_id"]].tokens >= 3_000
        ],
        key=lambda r: (
            0 if r.get("benchmarks_found") else 1,
            0 if r.get("limitation_quote") else 1,
            doc_by_id[r["arxiv_id"]].tokens,
            r["arxiv_id"],
        ),
    )

    selected_anchors: list[RealDocument] = []
    ref_rows: list[dict[str, Any]] = []
    used_tokens = 0
    # Leave room for additional real background arXiv papers if needed, while fitting N whole papers cleanly
    max_anchor_budget = int(target_tokens * 0.92)

    for rec in ranked_candidates:
        if len(selected_anchors) >= n_papers:
            break
        doc = doc_by_id[rec["arxiv_id"]]
        if used_tokens + doc.tokens > max_anchor_budget and len(selected_anchors) >= min(4, n_papers):
            continue
        selected_anchors.append(doc)
        used_tokens += doc.tokens
        ref_rows.append(
            {
                "paper_id": rec["arxiv_id"],
                "title": rec["title"],
                "year": rec["year"],
                "first_author": rec["first_author"],
                "benchmarks": rec["benchmarks_found"],
                "limitation_quote": rec.get("limitation_quote") or rec.get("conclusion_quote") or "",
            }
        )

    if len(selected_anchors) < 2:
        raise FileNotFoundError(
            "Insufficient real arXiv papers in data/arxiv/. Run `uv run savant-eval fetch arxiv` first."
        )

    anchor_positions = [
        0.03 + 0.94 * (i / max(1, len(selected_anchors) - 1)) for i in range(len(selected_anchors))
    ]
    corpus, meta = packer.pack(
        files=arxiv_docs,
        target_tokens=target_tokens,
        anchor_docs=selected_anchors,
        anchor_positions=anchor_positions,
        seed_offset=2401,
        domain_hint="arxiv",
    )

    # Order reference_rows strictly by their actual position in the packed corpus so middle_third_coverage is exact!
    anchor_offsets = meta.get("anchor_char_offsets", {})
    ref_rows.sort(key=lambda r: anchor_offsets.get(r["paper_id"], {}).get("start", 0))
    id_list_str = ", ".join(r["paper_id"] for r in ref_rows)

    yield EvalCase(
        case_id=f"t2_science_synthesis_{len(ref_rows)}p_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_science",
        tier=Tier.TIER2_SCIENCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL arXiv Literature Synthesis ({len(ref_rows)} Real Papers, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            f"You are conducting an exhaustive systematic literature review across ALL {len(ref_rows)} "
            "listed real arXiv papers in the corpus. Do NOT skip papers in the middle third of the prompt! "
            "For EVERY listed `paper_id`, extract its publication `year` (integer), `first_author` (exact "
            "first author name as written on the paper), `benchmarks` (list of benchmark/dataset names "
            "mentioned or evaluated in the paper, e.g. RULER, LongBench, NIAH, WikiText, PG-19, GSM8K, MMLU), "
            "and a `verbatim_quote` (an exact character-for-character sentence >= 40 chars copied verbatim "
            "from that paper describing a key finding or limitation). Return strictly valid JSON:\n"
            '{"papers": [{"paper_id": "<arxiv_id>", "year": 2025, "first_author": "...", '
            '"benchmarks": ["..."], "verbatim_quote": "..."}]}'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nTASK:\n"
            f"Extract the complete structured literature meta-table for ALL {len(ref_rows)} real arXiv "
            f"papers listed below (covering start, middle, and end of the corpus):\n{id_list_str}\n\n"
            "Return strictly valid JSON under key `papers`."
        ),
        response_format={"type": "json_object"},
        grader_type="science_meta_table",
        expected={
            "reference_rows": ref_rows,
            "mode": "real_arxiv",
        },
        metadata={
            "num_target_papers": len(ref_rows),
            "oracle_catalog_size": len(oracle_by_id),
            **meta,
        },
    )
