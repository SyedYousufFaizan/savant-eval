"""Tier 2D — Scientific & Medical Literature Synthesis (40 Papers, 1.5M-3M tokens).

Tests:
  - Structured Meta-Table extraction across ALL 40 papers (detects middle-third dropping!)
  - Cross-Paper Contradiction Mapping (3 pairs of papers reaching opposing conclusions due to
    methodological differences buried far apart in the corpus).
"""

from __future__ import annotations

import random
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


def build_tier2_science(config: RunConfig) -> Iterator[EvalCase]:
    """Yield Tier-2D Scientific Literature Synthesis benchmark across 40 papers."""
    target_tokens = config.tier2_science_tokens
    effort = config.efforts[0]
    arxiv_dir = config.data_dir / "arxiv"

    n_papers = 40 if target_tokens >= 256_000 else 16
    rng = random.Random(config.seed + 2401)
    datasets = ["LongBench-v2", "RULER-1M", "InfiniteBench", "NoLiMa-4M", "Scrolls-Pro"]
    metrics = ["Exact-Match", "Macro-F1", "Pass@1", "Recall@K"]

    ref_rows: list[dict[str, Any]] = []
    insertions: list[InsertionPoint] = []

    for i in range(1, n_papers + 1):
        pid = f"PAPER-{i:02d}"
        ds = datasets[i % len(datasets)]
        met = metrics[i % len(metrics)]
        score = round(62.0 + rng.uniform(0.5, 34.5), 1)
        lim = f"Evaluated only up to {rng.choice([128, 256, 512, 1024])}K context with synthetic padding"

        # Inject 2 crisp contradiction pairs with opposing conclusions
        extra_claim = ""
        if i == 3:
            ds, met, score = "RULER-1M", "Macro-F1", 91.4
            extra_claim = (
                "CONCLUSION: Static top-K block-sparse routing preserves >90% aggregation recall at 1M tokens "
                "(tested on synthetic uniform-density benchmarks with batch size 1)."
            )
        elif i == n_papers - 4:
            ds, met, score = "RULER-1M", "Macro-F1", 58.2
            extra_claim = (
                "CONCLUSION: CONTRADICTS static top-K block-sparse routing claims — on realistic clustered "
                "enterprise documents at 1M tokens, fixed top-K drops aggregation recall below 60%."
            )
        elif i == max(5, n_papers // 3):
            ds, met, score = "NoLiMa-4M", "Exact-Match", 84.6
            extra_claim = (
                "CONCLUSION: Learned query-key compression eliminates needle-in-a-haystack decay without "
                "test-time reasoning tokens."
            )
        elif i == min(n_papers - 1, (2 * n_papers) // 3 + 2):
            ds, met, score = "NoLiMa-4M", "Exact-Match", 47.9
            extra_claim = (
                "CONCLUSION: CONTRADICTS query-key compression sufficiency — on zero-lexical-overlap "
                "multi-hop chains, compression alone collapses to 47.9% unless test-time reasoning is enabled."
            )

        depth = 0.03 + 0.94 * ((i - 1) / max(1, n_papers - 1))
        insertions.append(
            InsertionPoint(
                depth=depth,
                label=pid,
                text=(
                    f"=== SCIENTIFIC STUDY {pid} | ARXIV:2601.{10000 + i} ===\n"
                    f"Title: Sparse Attention Scaling Analysis Study #{i}\n"
                    f"Benchmark Dataset: {ds} | Primary Metric: {met} | Headline Score: {score}\n"
                    f"Key Limitation: {lim}.\n"
                    f"{extra_claim}\n"
                ),
            )
        )
        ref_rows.append(
            {
                "paper_id": pid,
                "dataset": ds,
                "metric": met,
                "score": score,
                "limitations": lim,
            }
        )

    contra_a1, contra_b1 = "PAPER-03", f"PAPER-{n_papers - 4:02d}"
    contra_a2 = f"PAPER-{max(5, n_papers // 3):02d}"
    contra_b2 = f"PAPER-{min(n_papers - 1, (2 * n_papers) // 3 + 2):02d}"
    ref_contradictions = [
        {
            "paper_a": contra_a1,
            "paper_b": contra_b1,
            "topic": "Static top-K block-sparse routing aggregation recall at 1M tokens",
        },
        {
            "paper_a": contra_a2,
            "paper_b": contra_b2,
            "topic": "Query-key compression sufficiency without test-time reasoning on multi-hop chains",
        },
    ]

    builder = HaystackBuilder(
        seed=config.seed + 2401,
        real_corpus_dir=arxiv_dir if arxiv_dir.exists() else None,
    )
    corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions, mix_real_ratio=0.80)

    yield EvalCase(
        case_id=f"t2_science_synthesis_{n_papers}p_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_science",
        tier=Tier.TIER2_SCIENCE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Scientific Meta-Table & Contradiction Map ({n_papers} Papers, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            f"You are conducting a systematic literature review across ALL {n_papers} studies "
            f"(PAPER-01 through PAPER-{n_papers:02d}). Do NOT skip studies in the middle of the corpus! "
            "Return strictly valid JSON with keys:\n"
            '{"papers": [{"paper_id": "PAPER-01", "dataset": "...", "metric": "...", "score": 0.0, "limitations": "..."}], '
            '"contradictions": [{"paper_a": "PAPER-..", "paper_b": "PAPER-..", "reason": "..."}]}'
        ),
        user_prompt=(
            f"{corpus}\n\n---\nTASK:\n"
            f"1) Extract the complete structured meta-table for ALL {n_papers} papers "
            f"(PAPER-01 through PAPER-{n_papers:02d}).\n"
            "2) Identify the exact pairs of papers that reach opposing conclusions and explain the "
            "methodological difference."
        ),
        response_format={"type": "json_object"},
        grader_type="science_meta_table",
        expected={
            "reference_rows": ref_rows,
            "reference_contradictions": ref_contradictions,
        },
        metadata={"num_papers": n_papers, **meta},
    )
