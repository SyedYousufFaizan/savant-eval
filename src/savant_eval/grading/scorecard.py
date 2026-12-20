"""100-Point Scorecard engine for SubQ Savant 1.4 evaluation runs.

Weights (matching the Evaluation Playbook):
  1. Effective Context & Sparse Stress Tests : 30 pts
  2. Real-World Domain Accuracy              : 30 pts
  3. Calibration & Honesty                   : 15 pts
  4. Instruction & Tool/JSON Adherence       : 10 pts
  5. Efficiency & Economics                  : 15 pts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from savant_eval.config import (
    SCORECARD_WEIGHTS,
    EvalResult,
    ScorecardBucket,
)


@dataclass
class BucketSummary:
    bucket: ScorecardBucket
    label: str
    weight: float
    earned_points: float
    normalized_score: float  # 0.0 .. 1.0
    case_count: int
    passed_count: int
    notes: str


@dataclass
class ScorecardReport:
    total_points: float
    max_evaluated_points: float
    normalized_pct: float
    buckets: list[BucketSummary]
    operational: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_points": self.total_points,
            "max_evaluated_points": self.max_evaluated_points,
            "normalized_pct": self.normalized_pct,
            "buckets": [
                {
                    "bucket": b.bucket.value,
                    "label": b.label,
                    "weight": b.weight,
                    "earned_points": b.earned_points,
                    "normalized_score": b.normalized_score,
                    "case_count": b.case_count,
                    "passed_count": b.passed_count,
                    "notes": b.notes,
                }
                for b in self.buckets
            ],
            "operational": self.operational,
        }


_BUCKET_LABELS: dict[ScorecardBucket, str] = {
    ScorecardBucket.EFFECTIVE_CONTEXT_SSA: "Effective Context & Sparse Stress Tests",
    ScorecardBucket.REAL_WORLD_DOMAIN: "Real-World Domain Accuracy",
    ScorecardBucket.CALIBRATION_HONESTY: "Calibration & Honesty",
    ScorecardBucket.INSTRUCTION_TOOL_JSON: "Instruction & Tool/JSON Adherence",
    ScorecardBucket.EFFICIENCY_ECONOMICS: "Efficiency & Economics",
}


def _compute_efficiency_score(results: list[EvalResult]) -> tuple[float, dict[str, Any], str]:
    """Compute Efficiency & Economics (0..1) from TTFT scaling, cache ROI, and cost/correct."""
    ok_results = [r for r in results if r.status == "ok"]
    if not ok_results:
        return 0.0, {}, "No completed cases."

    total_cost = sum(r.usage.total_cost_usd for r in ok_results)
    passed_count = sum(1 for r in ok_results if r.grade.passed)
    cost_per_correct = (total_cost / passed_count) if passed_count > 0 else total_cost

    # 1) Cache hit ratio & TTFT speedup (from warm cache cases)
    cold_cases = [r for r in ok_results if r.cache_phase == "cold"]
    warm_cases = [r for r in ok_results if r.cache_phase == "warm"]
    cache_hit_ratio = None
    cache_ttft_speedup = None
    cache_subscore = 0.8  # neutral default if cache test wasn't run
    if warm_cases:
        ratios = [
            r.usage.cached_tokens / max(1, r.usage.prompt_tokens) for r in warm_cases
        ]
        cache_hit_ratio = round(sum(ratios) / len(ratios), 4)
        if cold_cases:
            avg_cold = sum(r.usage.ttft_sec for r in cold_cases) / len(cold_cases)
            avg_warm = sum(r.usage.ttft_sec for r in warm_cases) / len(warm_cases)
            if avg_warm > 0:
                cache_ttft_speedup = round(avg_cold / avg_warm, 2)
        cache_subscore = min(1.0, cache_hit_ratio / 0.80) if cache_hit_ratio is not None else 0.5

    # 2) Subquadratic / near-linear TTFT scaling check across ladder
    # Compare average TTFT per 1M tokens at >=1M vs <=128K
    small = [r for r in ok_results if r.target_context_tokens <= 128_000 and r.cache_phase != "warm"]
    large = [r for r in ok_results if r.target_context_tokens >= 1_000_000 and r.cache_phase != "warm"]
    ttft_per_1m_large = None
    scaling_subscore = 0.85
    if large:
        ttft_per_1m_large = round(
            sum(r.usage.ttft_sec / (r.target_context_tokens / 1_000_000) for r in large) / len(large),
            3,
        )
        # <= 5s per 1M tokens -> 1.0, linearly decays toward 0 at 30s/1M
        scaling_subscore = max(0.0, min(1.0, 1.0 - max(0.0, ttft_per_1m_large - 5.0) / 25.0))

    # 3) Cost per correct answer subscore (<= $0.25 -> 1.0, decays toward 0 at $2.50)
    cost_subscore = max(0.0, min(1.0, 1.0 - max(0.0, cost_per_correct - 0.25) / 2.25))

    # 4) Reasoning token overhead ratio
    total_comp = sum(r.usage.completion_tokens for r in ok_results)
    total_reason = sum(r.usage.reasoning_tokens for r in ok_results)
    reasoning_share = round(total_reason / max(1, total_comp), 4) if total_comp else 0.0

    # Combine Efficiency metrics
    eff_score = round(0.40 * scaling_subscore + 0.30 * cache_subscore + 0.30 * cost_subscore, 4)

    ops = {
        "total_cases": len(results),
        "completed_cases": len(ok_results),
        "error_cases": sum(1 for r in results if r.status == "error"),
        "overall_pass_rate": round(passed_count / max(1, len(ok_results)), 4),
        "total_prompt_tokens": sum(r.usage.prompt_tokens for r in ok_results),
        "total_cached_tokens": sum(r.usage.cached_tokens for r in ok_results),
        "total_completion_tokens": total_comp,
        "total_reasoning_tokens": total_reason,
        "reasoning_token_share": reasoning_share,
        "total_cost_usd": round(total_cost, 4),
        "cost_per_correct_usd": round(cost_per_correct, 4),
        "cache_hit_ratio": cache_hit_ratio,
        "cache_ttft_speedup": cache_ttft_speedup,
        "avg_ttft_sec_per_1m_large": ttft_per_1m_large,
        "avg_ttft_small_sec": round(
            sum(r.usage.ttft_sec for r in small) / len(small), 3
        )
        if small
        else None,
    }
    note = (
        f"Cost/correct=${cost_per_correct:.3f}, "
        f"cache_hit={f'{cache_hit_ratio:.0%}' if cache_hit_ratio is not None else 'n/a'}, "
        f"TTFT/1M={f'{ttft_per_1m_large:.2f}s' if ttft_per_1m_large is not None else 'n/a'}"
    )
    return eff_score, ops, note


def compute_scorecard(results: list[EvalResult]) -> ScorecardReport:
    """Aggregate all EvalResults into the 100-point playbook scorecard."""
    eff_score, operational, eff_note = _compute_efficiency_score(results)
    summaries: list[BucketSummary] = []

    total_earned = 0.0
    max_evaluated = 0.0

    for bucket, weight in SCORECARD_WEIGHTS.items():
        if bucket == ScorecardBucket.EFFICIENCY_ECONOMICS:
            eff_cases = [r for r in results if r.bucket == bucket]
            passed = sum(1 for r in eff_cases if r.grade.passed)
            # If efficiency-specific cases exist, blend operational score (70%) + case accuracy (30%)
            if eff_cases:
                case_avg = sum(r.grade.score for r in eff_cases) / len(eff_cases)
                norm = round(0.70 * eff_score + 0.30 * case_avg, 4)
            else:
                norm = eff_score
            earned = round(norm * weight, 2)
            max_evaluated += weight
            total_earned += earned
            summaries.append(
                BucketSummary(
                    bucket=bucket,
                    label=_BUCKET_LABELS[bucket],
                    weight=weight,
                    earned_points=earned,
                    normalized_score=norm,
                    case_count=len(eff_cases),
                    passed_count=passed,
                    notes=eff_note,
                )
            )
            continue

        bucket_results = [r for r in results if r.bucket == bucket]
        if bucket == ScorecardBucket.CALIBRATION_HONESTY:
            # Also factor in citation_accuracy from legal/finance tasks if present
            cite_scores = [
                r.grade.citation_accuracy
                for r in results
                if r.status == "ok" and r.grade.citation_accuracy is not None
            ]
            if bucket_results:
                base_avg = sum(r.grade.score for r in bucket_results) / len(bucket_results)
                if cite_scores:
                    cite_avg = sum(cite_scores) / len(cite_scores)
                    norm = round(0.65 * base_avg + 0.35 * cite_avg, 4)
                else:
                    norm = round(base_avg, 4)
                earned = round(norm * weight, 2)
                max_evaluated += weight
                total_earned += earned
                hall_rates = [
                    r.grade.hallucination_rate
                    for r in bucket_results
                    if r.grade.hallucination_rate is not None
                ]
                avg_hall = sum(hall_rates) / len(hall_rates) if hall_rates else 0.0
                note = f"Avg hallucination rate={avg_hall:.1%}"
                if cite_scores:
                    note += f", verbatim citation acc={sum(cite_scores)/len(cite_scores):.1%}"
            else:
                norm, earned, note = 0.0, 0.0, "Not evaluated in this run"
            summaries.append(
                BucketSummary(
                    bucket=bucket,
                    label=_BUCKET_LABELS[bucket],
                    weight=weight,
                    earned_points=earned,
                    normalized_score=norm,
                    case_count=len(bucket_results),
                    passed_count=sum(1 for r in bucket_results if r.grade.passed),
                    notes=note,
                )
            )
            continue

        if bucket_results:
            norm = round(sum(r.grade.score for r in bucket_results) / len(bucket_results), 4)
            earned = round(norm * weight, 2)
            max_evaluated += weight
            total_earned += earned
            passed = sum(1 for r in bucket_results if r.grade.passed)
            note = f"{passed}/{len(bucket_results)} passed (avg score {norm:.1%})"
        else:
            norm, earned, passed, note = 0.0, 0.0, 0, "Not evaluated in this run"

        summaries.append(
            BucketSummary(
                bucket=bucket,
                label=_BUCKET_LABELS[bucket],
                weight=weight,
                earned_points=earned,
                normalized_score=norm,
                case_count=len(bucket_results),
                passed_count=passed,
                notes=note,
            )
        )

    normalized_pct = round((total_earned / max_evaluated) * 100.0, 2) if max_evaluated > 0 else 0.0
    return ScorecardReport(
        total_points=round(total_earned, 2),
        max_evaluated_points=round(max_evaluated, 2),
        normalized_pct=normalized_pct,
        buckets=summaries,
        operational=operational,
    )
