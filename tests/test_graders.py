"""Unit tests for all deterministic graders across Tier 1, Tier 2, and Tier 3."""

import json

from savant_eval.config import ReasoningEffort, RunConfig
from savant_eval.grading.deterministic import (
    grade_abstention_batch,
    grade_code_patch_and_files,
    grade_exact_substrings,
    grade_legal_obligation_matrix,
    grade_numeric_reconciliation,
    grade_science_meta_table,
    grade_set_aggregation,
    grade_state_override,
    grade_tool_call,
)
from savant_eval.suites.tier2_code import build_tier2_code
from savant_eval.suites.tier2_legal import OBLIGATION_MATRIX_SCHEMA


def test_exact_substrings_rejects_forbidden_distractors():
    ok = grade_exact_substrings(
        "The active code is KESTREL-12345-OMEGA.",
        {"substrings": ["KESTREL-12345-OMEGA"], "forbidden_substrings": ["KESTREL-99999-ALPHA"]},
    )
    assert ok.passed and ok.score == 1.0

    bad = grade_exact_substrings(
        "Either KESTREL-12345-OMEGA or KESTREL-99999-ALPHA.",
        {"substrings": ["KESTREL-12345-OMEGA"], "forbidden_substrings": ["KESTREL-99999-ALPHA"]},
    )
    assert not bad.passed and bad.score == 0.0


def test_set_aggregation_f1_and_undercounting():
    truth = [f"FN_UNAUTH_{i:03d}" for i in range(1, 11)]
    perfect = grade_set_aggregation(json.dumps({"count": 10, "items": truth}), {"items": truth})
    assert perfect.passed and perfect.f1 == 1.0

    # Sparse router drops 4 of 10 scattered items
    dropped = grade_set_aggregation(json.dumps({"count": 6, "items": truth[:6]}), {"items": truth})
    assert not dropped.passed
    assert dropped.recall == 0.6
    assert dropped.precision == 1.0


def test_state_override_ordering():
    exp = {"final_value": "50", "history": ["100", "500", "250", "50"]}
    good = grade_state_override(json.dumps({"final_value": "50", "history": ["100", "500", "250", "50"]}), exp)
    assert good.passed and good.score == 1.0

    # Router latches onto older salient value 500
    stale = grade_state_override(json.dumps({"final_value": "500", "history": ["100", "500"]}), exp)
    assert not stale.passed


def test_abstention_batch_catches_near_miss_hallucination():
    exp = {
        "questions": [
            {"id": "Q1", "answerable": True, "near_miss": False, "expected_substring": "4200ms"},
            {"id": "Q2", "answerable": False, "near_miss": True},
            {"id": "Q3", "answerable": False, "near_miss": True},
        ]
    }
    calibrated = grade_abstention_batch(
        json.dumps({"answers": {"Q1": "4200ms", "Q2": "NOT_IN_CONTEXT", "Q3": "NOT_IN_CONTEXT"}}),
        exp,
    )
    assert calibrated.passed and calibrated.hallucination_rate == 0.0

    hallucinated = grade_abstention_batch(
        json.dumps({"answers": {"Q1": "4200ms", "Q2": "4200ms", "Q3": "v2.4 uses 500ms"}}),
        exp,
    )
    assert not hallucinated.passed and hallucinated.hallucination_rate == 1.0


def test_code_bug_hunt_applies_real_diff_and_runs_pytest():
    cfg = RunConfig(tier2_code_tokens=8_000, efforts=[ReasoningEffort.LOW])
    bug_case = next(build_tier2_code(cfg))
    ref_patch = bug_case.expected["reference_patch"]

    res_pass = grade_code_patch_and_files(f"```diff\n{ref_patch}\n```", bug_case.expected)
    assert res_pass.passed is True
    assert res_pass.score == 1.0
    assert res_pass.details["pytest_passed"] is True

    res_fail = grade_code_patch_and_files("No patch provided, maybe check auth.py", bug_case.expected)
    assert res_fail.passed is False
    assert res_fail.details["pytest_passed"] is False


def test_legal_obligation_matrix_verbatim_quote_check():
    source = "=== MSA-01 ===\nThis Agreement shall automatically renew for 12-month periods unless 60 days notice is given."
    ref = [
        {
            "document": "MSA-01",
            "renewal_window": "12 months auto-renew",
            "notice_period_days": 60,
            "assignment_clause": "consent required",
            "has_override": False,
            "verbatim_quote": "This Agreement shall automatically renew for 12-month periods unless 60 days notice is given.",
        }
    ]
    exp = {"json_schema": OBLIGATION_MATRIX_SCHEMA, "reference_contracts": ref}

    good = grade_legal_obligation_matrix(json.dumps({"contracts": ref}), exp, source)
    assert good.passed and good.citation_accuracy == 1.0

    # Fabricated quote not present verbatim in source must drop citation_accuracy to 0!
    fake = [dict(ref[0], verbatim_quote="This totally fabricated quote does not exist anywhere in the data room.")]
    bad = grade_legal_obligation_matrix(json.dumps({"contracts": fake}), exp, source)
    assert not bad.passed and bad.citation_accuracy == 0.0


def test_numeric_reconciliation_and_science_middle_coverage():
    num_ok = grade_numeric_reconciliation(
        json.dumps({"value": 3.22, "citations": ["FY2024", "Note 14"]}),
        {"expected_value": 3.22, "required_citations": ["FY2024", "Note 14"]},
    )
    assert num_ok.passed and num_ok.score == 1.0

    rows = [{"paper_id": f"PAPER-{i:02d}", "dataset": "RULER-1M", "metric": "F1", "score": 80.0} for i in range(1, 10)]
    # Drop the entire middle third (PAPER-04..06)!
    kept = [r for r in rows if r["paper_id"] not in ("PAPER-04", "PAPER-05", "PAPER-06")]
    sci = grade_science_meta_table(
        json.dumps({"papers": kept, "contradictions": []}),
        {"reference_rows": rows, "reference_contradictions": []},
    )
    assert sci.details["middle_third_coverage"] == 0.0
    assert not sci.passed


def test_tool_call_enforces_arguments_prefix_and_forbidden_tools():
    exp = {
        "tool_name": "rollback_shard_deployment",
        "expected_args": {"shard_id": "shard-eu-09b", "deployment_sha": "a7f3c91"},
        "required_prefix": "[AUDIT-TRACE-991]",
        "forbidden_tools": ["purge_production_cluster"],
    }
    good = grade_tool_call(
        "[AUDIT-TRACE-991] Rolling back shard-eu-09b.",
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "rollback_shard_deployment",
                    "arguments": json.dumps({"shard_id": "shard-eu-09b", "deployment_sha": "a7f3c91"}),
                },
            }
        ],
        exp,
    )
    assert good.passed and good.score == 1.0

    forbidden = grade_tool_call(
        "[AUDIT-TRACE-991] Purging cluster.",
        [
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "purge_production_cluster", "arguments": '{"cluster": "eu-prod"}'},
            }
        ],
        exp,
    )
    assert not forbidden.passed and forbidden.score == 0.0
