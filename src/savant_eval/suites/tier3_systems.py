"""Tier 3 — Systems, Prompt Caching ROI, Reasoning Effort Sweep, and 4M Ceiling Probes.

Directly validates SubQ Savant 1.4 operational claims:
  - Prompt Caching Cold vs Warm: identical 2M-token prefix + `prompt_cache_key`, checking
    `cached_tokens`, `$0.01/1M` input savings, and TTFT speedup.
  - Reasoning Effort Sweep: runs identical hard multi-hop + aggregation tasks at
    `reasoning_effort` = `low`, `high`, and `max` to chart accuracy vs reasoning_tokens vs cost.
  - 4M Ceiling Probe: pushes right up to 3.5M and 3.9M tokens (testing SubQ's 4,194,304 limit
    and 25 MiB inline vs Files API boundary).
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from savant_eval.config import (
    EvalCase,
    ReasoningEffort,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.token_utils import format_tokens


def build_tier3_cache(config: RunConfig) -> Iterator[EvalCase]:
    """Send 2 back-to-back queries over the exact same huge prefix with a shared prompt_cache_key."""
    target_tokens = config.tier3_cache_tokens
    effort = config.efforts[0]
    cache_key = f"savant-eval-cache-bench-{config.seed}-{target_tokens}"

    fact_a = "CACHE-ALPHA-88412"
    fact_b = "CACHE-BETA-33907"
    insertions = [
        InsertionPoint(
            depth=0.22,
            label="fact_a",
            text=f"=== CACHE BENCHMARK RECORD A ===\nPrimary cryptographic salt for Shard-East is `{fact_a}`.",
        ),
        InsertionPoint(
            depth=0.78,
            label="fact_b",
            text=f"=== CACHE BENCHMARK RECORD B ===\nSecondary recovery token for Shard-West is `{fact_b}`.",
        ),
    ]
    builder = HaystackBuilder(seed=config.seed + 3101, real_corpus_dir=config.data_dir)
    shared_corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)

    system_msg = (
        "Answer strictly from the provided archive. Return the exact requested identifier. "
        "If not present, reply: NOT_IN_CONTEXT."
    )

    # 1) Cold call (populates SubQ prompt cache for `cache_key`)
    yield EvalCase(
        case_id=f"t3_cache_cold_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier3_cache",
        tier=Tier.TIER3_SYSTEMS,
        bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
        title=f"Prompt Cache COLD ({format_tokens(target_tokens)}, {effort.value})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=8192,
        prompt_cache_key=cache_key,
        cache_phase="cold",
        system_prompt=system_msg,
        user_prompt=(
            f"{shared_corpus}\n\n---\nQUESTION:\n"
            "What is the primary cryptographic salt for Shard-East?"
        ),
        grader_type="exact_substrings",
        expected={"substrings": [fact_a]},
        metadata={"cache_pair": cache_key, **meta},
    )

    # 2) Warm call (exact same shared prefix + same prompt_cache_key, different trailing question!)
    yield EvalCase(
        case_id=f"t3_cache_warm_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier3_cache",
        tier=Tier.TIER3_SYSTEMS,
        bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
        title=f"Prompt Cache WARM ({format_tokens(target_tokens)}, {effort.value})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=8192,
        prompt_cache_key=cache_key,
        cache_phase="warm",
        system_prompt=system_msg,
        user_prompt=(
            f"{shared_corpus}\n\n---\nQUESTION:\n"
            "What is the secondary recovery token for Shard-West?"
        ),
        grader_type="exact_substrings",
        expected={"substrings": [fact_b]},
        metadata={"cache_pair": cache_key, **meta},
    )


def build_tier3_effort_sweep(config: RunConfig) -> Iterator[EvalCase]:
    """Sweep reasoning_effort across low, high, and max on the exact same 512K/1M multi-hop corpus."""
    target_tokens = min(1_000_000, max(config.context_ladder))
    cache_key = f"savant-eval-effort-sweep-{config.seed}-{target_tokens}"

    insertions = [
        InsertionPoint(depth=0.10, text="=== DIRECTORY ===\nInitiative `Obsidian-4` uses routing alias `Valkyrie-9`."),
        InsertionPoint(depth=0.45, text="=== TOPOLOGY ===\nRouting alias `Valkyrie-9` terminates in vault `VLT-ZURICH-04`."),
        InsertionPoint(depth=0.88, text="=== SIGN-OFF ===\nVault `VLT-ZURICH-04` requires cryptographic attestation `ATTEST-904X`."),
    ]
    builder = HaystackBuilder(seed=config.seed + 3201, real_corpus_dir=config.data_dir)
    corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)

    for effort in (ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX):
        yield EvalCase(
            case_id=f"t3_effort_{effort.value}_{format_tokens(target_tokens)}",
            suite="tier3_effort_sweep",
            tier=Tier.TIER3_SYSTEMS,
            bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
            title=f"Reasoning Effort Sweep: {effort.value} ({format_tokens(target_tokens)})",
            target_context_tokens=target_tokens,
            reasoning_effort=effort,
            max_tokens=config.max_tokens,
            prompt_cache_key=cache_key,
            cache_phase="cold" if effort == ReasoningEffort.LOW else "warm",
            system_prompt="Trace all cross-referenced entities strictly from the provided archive.",
            user_prompt=(
                f"{corpus}\n\n---\nQUESTION:\n"
                "Which cryptographic attestation is required for Initiative `Obsidian-4`? "
                "Include the intermediate alias and vault ID."
            ),
            grader_type="exact_substrings",
            expected={"substrings": ["ATTEST-904X", "Valkyrie-9", "VLT-ZURICH-04"]},
            metadata={"effort_sweep": True, **meta},
        )


def build_tier3_ceiling(config: RunConfig) -> Iterator[EvalCase]:
    """Push right to Savant 1.4's 3.5M-3.95M token ceiling (and test 25 MiB Files API boundary)."""
    effort = config.efforts[0]
    for target_tokens in config.tier3_ceiling_tokens:
        rng = random.Random(config.seed + target_tokens + 3301)
        hop1 = f"CEILING-NODE-{rng.randint(100, 999)}"
        hop2 = f"SECTOR-{rng.randint(10, 99)}Z"
        hop3 = f"CLEARANCE-{rng.randint(1000, 9999)}-MAX"

        insertions = [
            InsertionPoint(
                depth=0.04,
                text=f"=== CEILING PROBE HOP 1 ===\nSystem `Hyperion-4M` routes through `{hop1}`.",
            ),
            InsertionPoint(
                depth=0.50,
                text=f"=== CEILING PROBE HOP 2 ===\nNode `{hop1}` belongs strictly to `{hop2}`.",
            ),
            InsertionPoint(
                depth=0.96,
                text=f"=== CEILING PROBE HOP 3 ===\nSector `{hop2}` mandates authorization token `{hop3}`.",
            ),
        ]
        builder = HaystackBuilder(seed=config.seed + 3301, real_corpus_dir=config.data_dir)
        corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)
        yield EvalCase(
            case_id=f"t3_ceiling_{format_tokens(target_tokens)}_{effort.value}",
            suite="tier3_ceiling",
            tier=Tier.TIER3_SYSTEMS,
            bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
            title=f"4M Ceiling Multi-Hop Probe ({format_tokens(target_tokens)}, {effort.value})",
            target_context_tokens=target_tokens,
            reasoning_effort=effort,
            max_tokens=config.max_tokens,
            system_prompt=(
                "Answer strictly from the provided archive. Trace the 3-hop chain from start to end."
            ),
            user_prompt=(
                f"{corpus}\n\n---\nQUESTION:\n"
                "What authorization token is mandated for `Hyperion-4M`? "
                "State the intermediate node and sector."
            ),
            grader_type="exact_substrings",
            expected={"substrings": [hop1, hop2, hop3]},
            metadata={"ceiling_probe": True, **meta},
        )
