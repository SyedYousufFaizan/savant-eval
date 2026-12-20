"""Tests for SubQ Savant 1.4 guardrails, pricing math, and 100-point scorecard."""

import pytest

from savant_eval.config import (
    EvalCase,
    EvalResult,
    GradeResult,
    ReasoningEffort,
    ScorecardBucket,
    Tier,
    UsageMetrics,
)
from savant_eval.grading.scorecard import compute_scorecard
from savant_eval.providers.base import SUBQ_SAVANT_14_PRICING


def test_forbid_mixing_tools_and_response_format():
    with pytest.raises(ValueError, match="must not combine"):
        EvalCase(
            case_id="bad_mix",
            suite="test",
            tier=Tier.TIER2_AGENTIC,
            bucket=ScorecardBucket.INSTRUCTION_TOOL_JSON,
            title="Invalid mix",
            target_context_tokens=1000,
            system_prompt="sys",
            user_prompt="usr",
            tools=[{"type": "function", "function": {"name": "foo", "parameters": {}}}],
            response_format={"type": "json_object"},
            grader_type="tool_call",
        )


def test_subq_savant_14_pricing():
    # 3M input tokens where 2.8M are cached + 10K output tokens
    # Uncached: 0.2M * $0.10 = $0.02
    # Cached:   2.8M * $0.01 = $0.028
    # Output:   0.01M * $0.50 = $0.005
    # Total = $0.053
    in_c, cache_c, out_c, tot = SUBQ_SAVANT_14_PRICING.compute_cost(
        prompt_tokens=3_000_000, cached_tokens=2_800_000, completion_tokens=10_000
    )
    assert in_c == pytest.approx(0.02, abs=1e-5)
    assert cache_c == pytest.approx(0.028, abs=1e-5)
    assert out_c == pytest.approx(0.005, abs=1e-5)
    assert tot == pytest.approx(0.053, abs=1e-5)


def test_scorecard_100_point_weights():
    results = []
    for i, bucket in enumerate(ScorecardBucket):
        results.append(
            EvalResult(
                run_id="r1",
                provider="mock",
                model="subq-savant-1.4-mock",
                case_id=f"c_{i}",
                suite="s",
                tier=Tier.TIER1_SSA,
                bucket=bucket,
                title=f"Case {i}",
                target_context_tokens=1_000_000,
                reasoning_effort=ReasoningEffort.HIGH,
                cache_phase="warm" if bucket == ScorecardBucket.EFFICIENCY_ECONOMICS else "none",
                status="ok",
                usage=UsageMetrics(
                    prompt_tokens=1_000_000,
                    cached_tokens=900_000 if bucket == ScorecardBucket.EFFICIENCY_ECONOMICS else 0,
                    completion_tokens=1000,
                    reasoning_tokens=700,
                    visible_output_tokens=300,
                    ttft_sec=2.0,
                    total_sec=4.0,
                    total_cost_usd=0.10,
                ),
                grade=GradeResult(passed=True, score=1.0, citation_accuracy=1.0, hallucination_rate=0.0),
            )
        )
    sc = compute_scorecard(results)
    assert sc.max_evaluated_points == 100.0
    assert sc.total_points >= 95.0
    assert len(sc.buckets) == 5
