"""Registry of all Tier 1, Tier 2, and Tier 3 evaluation suites."""

from __future__ import annotations

from collections.abc import Iterator

from savant_eval.config import EvalCase, RunConfig
from savant_eval.suites.base import SuiteBuilder
from savant_eval.suites.tier1_ssa import (
    build_tier1_abstention,
    build_tier1_aggregation,
    build_tier1_multihop,
    build_tier1_niah,
    build_tier1_overrides,
)
from savant_eval.suites.tier2_agentic import build_tier2_agentic
from savant_eval.suites.tier2_code import build_tier2_code
from savant_eval.suites.tier2_finance import build_tier2_finance
from savant_eval.suites.tier2_legal import build_tier2_legal
from savant_eval.suites.tier2_multimodal import build_tier2_multimodal
from savant_eval.suites.tier2_science import build_tier2_science
from savant_eval.suites.tier3_systems import (
    build_tier3_cache,
    build_tier3_ceiling,
    build_tier3_effort_sweep,
)

SUITE_REGISTRY: dict[str, SuiteBuilder] = {
    "tier1_niah": build_tier1_niah,
    "tier1_multihop": build_tier1_multihop,
    "tier1_aggregation": build_tier1_aggregation,
    "tier1_overrides": build_tier1_overrides,
    "tier1_abstention": build_tier1_abstention,
    "tier2_code": build_tier2_code,
    "tier2_legal": build_tier2_legal,
    "tier2_finance": build_tier2_finance,
    "tier2_science": build_tier2_science,
    "tier2_multimodal": build_tier2_multimodal,
    "tier2_agentic": build_tier2_agentic,
    "tier3_cache": build_tier3_cache,
    "tier3_effort_sweep": build_tier3_effort_sweep,
    "tier3_ceiling": build_tier3_ceiling,
}

SUITE_GROUPS: dict[str, list[str]] = {
    "tier1": [
        "tier1_niah",
        "tier1_multihop",
        "tier1_aggregation",
        "tier1_overrides",
        "tier1_abstention",
    ],
    "tier2": [
        "tier2_code",
        "tier2_legal",
        "tier2_finance",
        "tier2_science",
        "tier2_multimodal",
        "tier2_agentic",
    ],
    "tier3": [
        "tier3_cache",
        "tier3_effort_sweep",
        "tier3_ceiling",
    ],
    "all": list(SUITE_REGISTRY.keys()),
}


def resolve_suite_names(requested: list[str]) -> list[str]:
    """Expand group aliases ('tier1', 'tier2', 'tier3', 'all') into ordered unique suite names."""
    resolved: list[str] = []
    seen: set[str] = set()
    for name in requested:
        targets = SUITE_GROUPS.get(name, [name])
        for t in targets:
            if t not in SUITE_REGISTRY:
                raise ValueError(
                    f"Unknown suite '{t}'. Valid suites: {', '.join(SUITE_REGISTRY)} "
                    f"or groups: {', '.join(SUITE_GROUPS)}"
                )
            if t not in seen:
                seen.add(t)
                resolved.append(t)
    return resolved


def iter_eval_cases(config: RunConfig) -> Iterator[EvalCase]:
    """Lazily yield all EvalCases configured in `config.suites`."""
    for suite_name in resolve_suite_names(config.suites):
        yield from SUITE_REGISTRY[suite_name](config)
