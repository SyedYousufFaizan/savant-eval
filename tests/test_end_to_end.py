"""End-to-end integration test running all 3 tiers on MockProvider, resuming, and generating reports."""

from pathlib import Path

from savant_eval.config import ReasoningEffort, RunConfig
from savant_eval.reporting import generate_reports
from savant_eval.runner import estimate_run, load_results_jsonl, run_evaluation


def test_end_to_end_all_tiers_mock_and_resume(tmp_path: Path):
    cfg = RunConfig(
        name="e2e-test",
        provider="mock",
        model="subq-savant-1.4-mock",
        context_ladder=[16_000, 32_000],
        efforts=[ReasoningEffort.LOW],
        tier1_depths=[0.05, 0.50, 0.95],
        tier1_aggregation_count=8,
        tier1_override_steps=5,
        tier1_abstention_questions=6,
        tier2_code_tokens=16_000,
        tier2_legal_tokens=16_000,
        tier2_finance_tokens=16_000,
        tier2_science_tokens=16_000,
        tier2_multimodal_tokens=16_000,
        tier2_agentic_tokens=16_000,
        tier3_cache_tokens=16_000,
        tier3_ceiling_tokens=[32_000],
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
    )

    est = estimate_run(cfg)
    assert est.total_cases > 20
    assert est.estimated_total_cost_usd > 0

    ledger, results = run_evaluation(cfg)
    assert ledger.exists()
    assert len(results) == est.total_cases
    assert all(r.status == "ok" for r in results)

    # Verify resume skips 100% of already completed cases without duplicating lines
    ledger2, results2 = run_evaluation(cfg, resume_ledger=ledger)
    assert ledger2 == ledger
    assert len(load_results_jsonl(ledger)) == len(results)
    assert len(results2) == len(results)

    # Verify all reports & charts generate cleanly
    out = generate_reports(results, ledger.parent)
    assert out["scorecard_json"].exists()
    assert out["markdown"].exists()
    assert out["html"].exists()
    assert (out["charts_dir"] / "scorecard_breakdown.png").exists()
    assert (out["charts_dir"] / "accuracy_vs_context.png").exists()
    assert (out["charts_dir"] / "ttft_scaling.png").exists()
    assert (out["charts_dir"] / "niah_heatmap.png").exists()
