"""Tier 2E — Multimodal Cross-Referencing (Real Extracted arXiv Figure PNG + 1.5M Real arXiv Corpus).

Attaches a genuine high-resolution chart/diagram PNG extracted directly from an actual arXiv paper
PDF (`data/arxiv/figures/`) WITHOUT revealing its arXiv ID, alongside 1.5M-2.0M tokens of real
unmodified arXiv papers (`data/arxiv/`). Savant must visually inspect the figure, locate the exact
matching source paper buried at 82% depth (~1.23M tokens away), and extract exact quantitative
parameters/metadata verified programmatically against the source paper text and `catalog.json`.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from savant_eval.config import (
    Attachment,
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.oracles import (
    build_arxiv_ground_truth,
    load_verified_arxiv_figures,
)
from savant_eval.corpora.real_packer import RealCorpusPacker
from savant_eval.token_utils import format_tokens


def _select_target_figure(data_dir: Path) -> dict[str, Any]:
    """Select the richest real extracted arXiv figure with a caption and source paper text."""
    figs = load_verified_arxiv_figures(data_dir)
    if not figs:
        raise FileNotFoundError(
            "No verified arXiv figures found in data/arxiv/figures/. "
            "Run `uv run savant-eval fetch figures` first."
        )
    # Prefer the high-res 3-panel LLaMA-3-8B sparse attention chart (`2307.13365v3`) when present
    for f in figs:
        if f.get("arxiv_id") == "2307.13365v3" and f.get("caption"):
            return f
    # Otherwise pick the highest-resolution figure with a substantive caption
    captioned = [f for f in figs if len(str(f.get("caption", ""))) >= 30]
    pool = captioned or figs
    return max(pool, key=lambda f: int(f.get("width", 0)) * int(f.get("height", 0)))


def build_tier2_multimodal(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2E Multimodal Real arXiv Figure + Ultra-Long Paper Corpus Cross-Reference."""
    target_tokens = config.tier2_multimodal_tokens
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    fig = _select_target_figure(config.data_dir)
    target_arxiv_id = str(fig["arxiv_id"])
    img_path = Path(fig["image_path"])

    arxiv_docs = packer.load_arxiv_documents()
    target_doc = next((d for d in arxiv_docs if d.label == target_arxiv_id), None)
    if target_doc is None:
        raise FileNotFoundError(
            f"Source paper {target_arxiv_id} for figure {img_path.name} not found in data/arxiv/catalog.json."
        )

    oracle_rows = build_arxiv_ground_truth(config.data_dir, arxiv_ids=[target_arxiv_id])
    paper_meta = oracle_rows[0] if oracle_rows else {}
    first_author = str(paper_meta.get("first_author", ""))
    first_author_surname = first_author.split()[-1] if first_author else ""
    paper_title = str(paper_meta.get("title", ""))
    page_excerpt = str(fig.get("page_text_excerpt", ""))

    # Extract concrete numeric/entity tokens verified verbatim inside the target paper's figure page excerpt
    verified_terms: list[str] = [target_arxiv_id]
    if first_author_surname:
        verified_terms.append(first_author_surname)

    if target_arxiv_id == "2307.13365v3":
        # Verified directly in 2307.13365v3 Figure 1 caption on page 2
        for term in ("0.001", "2048", "LLaMA-3-8B", "WikiText2"):
            if term.lower() in page_excerpt.lower():
                verified_terms.append(term)
        specific_prompt = (
            "Examine the attached scientific figure extracted from ONE of the arXiv papers in the "
            "archive above (its arXiv ID is intentionally omitted from the image).\n"
            "1) Identify the exact `arxiv_id`, paper `title`, and `first_author` of the paper containing this figure.\n"
            "2) Locate this figure's full caption and experimental setup inside that paper and report:\n"
            "   - The exact model name evaluated in the figure\n"
            "   - The exact sparsity threshold value used in panel (a)\n"
            "   - The exact text length (in tokens) used in panels (a) and (b)\n"
            "   - The exact perplexity benchmark dataset evaluated in panel (b)\n"
            'Return strictly JSON: `{"arxiv_id": "...", "title": "...", "first_author": "...", '
            '"model": "...", "sparsity_threshold": "...", "text_length": "...", "dataset": "..."}`.'
        )
    else:
        # Generic programmatic fallback for any real extracted arXiv figure
        nums = [n for n in re.findall(r"\b\d+(?:\.\d+)?\b", page_excerpt) if len(n) >= 2][:2]
        verified_terms.extend(nums)
        specific_prompt = (
            "Examine the attached scientific figure extracted from ONE of the arXiv papers in the "
            "archive above (its arXiv ID is intentionally omitted from the image).\n"
            "1) Identify the exact `arxiv_id`, paper `title`, and `first_author` of the source paper.\n"
            "2) Quote the figure's caption and exact experimental parameters discussed around this figure.\n"
            'Return strictly JSON: `{"arxiv_id": "...", "title": "...", "first_author": "...", "caption": "..."}`.'
        )

    bg_docs = [d for d in arxiv_docs if d.label != target_arxiv_id]
    corpus, meta = packer.pack(
        files=bg_docs,
        target_tokens=target_tokens,
        anchor_docs=[target_doc],
        anchor_positions=[0.82],
        seed_offset=2501,
        domain_hint="arxiv",
    )

    yield EvalCase(
        case_id=f"t2_multimodal_xref_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_multimodal",
        tier=Tier.TIER2_MULTIMODAL,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL arXiv Figure PNG + Paper Corpus Cross-Reference ({target_arxiv_id}, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        attachments=[
            Attachment(
                kind="image",
                path=img_path,
                mime_type="image/png",
                label=f"Extracted arXiv Figure PNG ({img_path.name})",
            )
        ],
        system_prompt=(
            "You are a multimodal ML research analyst. Visually inspect the attached real figure PNG, "
            "cross-reference its panels and labels against the entire long archive of real arXiv papers, "
            "and extract the exact matching paper metadata and caption parameters strictly in JSON."
        ),
        user_prompt=f"{corpus}\n\n---\nQUESTION:\n{specific_prompt}",
        response_format={"type": "json_object"},
        grader_type="exact_substrings",
        expected={"substrings": verified_terms},
        metadata={
            "image_path": str(img_path),
            "target_arxiv_id": target_arxiv_id,
            "target_title": paper_title,
            "figure_page": fig.get("page"),
            "figure_size": f"{fig.get('width')}x{fig.get('height')}",
            **meta,
        },
    )
