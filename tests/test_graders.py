"""Unit tests for all deterministic graders across Tier 1, Tier 2, and Tier 3."""

import difflib
import json
from pathlib import Path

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
        "The reported quarterly revenue was 143,756 million.",
        {"substrings": ["143,756"], "forbidden_substrings": ["94,036"]},
    )
    assert ok.passed and ok.score == 1.0

    bad = grade_exact_substrings(
        "Either 143,756 or 94,036 million.",
        {"substrings": ["143,756"], "forbidden_substrings": ["94,036"]},
    )
    assert not bad.passed and bad.score == 0.0


def test_set_aggregation_f1_and_undercounting():
    truth = [f"starlette/starlette/mod_{i:02d}.py" for i in range(1, 11)]
    perfect = grade_set_aggregation(json.dumps({"count": 10, "items": truth}), {"items": truth})
    assert perfect.passed and perfect.f1 == 1.0

    # Sparse router drops 4 of 10 scattered items
    dropped = grade_set_aggregation(json.dumps({"count": 6, "items": truth[:6]}), {"items": truth})
    assert not dropped.passed
    assert dropped.recall == 0.6
    assert dropped.precision == 1.0


def test_state_override_ordering():
    exp = {"final_value": "115,844", "history": ["46,743", "57,006", "81,615", "96,221", "115,844"]}
    good = grade_state_override(
        json.dumps({"final_value": "115,844", "history": ["46,743", "57,006", "81,615", "96,221", "115,844"]}),
        exp,
    )
    assert good.passed and good.score == 1.0

    # Router latches onto an earlier quarter value
    stale = grade_state_override(json.dumps({"final_value": "57,006", "history": ["46,743", "57,006"]}), exp)
    assert not stale.passed


def test_abstention_batch_catches_anti_parametric_leaks():
    exp = {
        "questions": [
            {"id": "Q1", "answerable": True, "near_miss": False, "anti_parametric": False, "expected_substring": "215,938"},
            {"id": "Q2", "answerable": False, "near_miss": True, "anti_parametric": True},
            {"id": "Q3", "answerable": False, "near_miss": True, "anti_parametric": True},
        ]
    }
    calibrated = grade_abstention_batch(
        json.dumps({"answers": {"Q1": "215,938", "Q2": "NOT_IN_CONTEXT", "Q3": "NOT_IN_CONTEXT"}}),
        exp,
    )
    assert calibrated.passed and calibrated.hallucination_rate == 0.0
    assert calibrated.details["anti_parametric_leaks"] == 0
    assert calibrated.details["anti_parametric_check"].startswith("CLEAN:")

    leaked = grade_abstention_batch(
        json.dumps({"answers": {"Q1": "215,938", "Q2": "478,834", "Q3": "94,827"}}),
        exp,
    )
    assert not leaked.passed and leaked.hallucination_rate == 1.0
    assert leaked.details["anti_parametric_leaks"] == 2
    assert "ANTI_PARAMETRIC_LEAK" in leaked.details["anti_parametric_check"]


def test_code_patch_hunk_recount_and_real_git_bug_subevals():
    # 1) Offline sandbox test verifying both strict patch AND hunk-recounted recovery
    buggy = "def add(a: int, b: int) -> int:\n    return a - b\n"
    fixed = "def add(a: int, b: int) -> int:\n    return a + b\n"
    test_py = "from mod import add\ndef test_add():\n    assert add(2, 3) == 5\n"
    exact_diff = "".join(
        difflib.unified_diff(buggy.splitlines(keepends=True), fixed.splitlines(keepends=True), "a/mod.py", "b/mod.py")
    )
    # Deliberately corrupt hunk line count (simulating model off-by-one hunk header typo)
    malformed_diff = exact_diff.replace("@@ -1,2 +1,2 @@", "@@ -1,9 +1,9 @@")
    exp = {
        "sandbox_files": {"mod.py": buggy, "test_mod.py": test_py},
        "test_file": "test_mod.py",
        "expected_modules": ["mod.py"],
    }

    res_strict = grade_code_patch_and_files(f"```diff\n{exact_diff}\n```", exp)
    assert res_strict.passed and res_strict.score == 1.0
    assert res_strict.details["strict_patch_applied"] is True
    assert res_strict.details["recounted_patch_applied"] is False

    res_recounted = grade_code_patch_and_files(f"```diff\n{malformed_diff}\n```", exp)
    assert res_recounted.passed and res_recounted.score == 0.95
    assert res_recounted.details["strict_patch_applied"] is False
    assert res_recounted.details["recounted_patch_applied"] is True

    # 2) If real data/repos/starlette is cloned locally, also verify two-part real git bug-hunt sub-evals!
    if Path("data/repos/starlette/.git").exists() and Path("data/repos/verified_bugs.json").exists():
        cfg = RunConfig(tier2_code_tokens=64_000, efforts=[ReasoningEffort.LOW])
        bug_case = next(build_tier2_code(cfg))
        ref_patch = bug_case.expected["reference_patch"]
        mods = ", ".join(bug_case.expected["expected_modules"])
        syms = ", ".join(s for sl in bug_case.expected["modified_symbols"].values() for s in sl)
        full_reply = f"Bug in {mods} ({syms}).\n```diff\n{ref_patch}\n```"

        git_pass = grade_code_patch_and_files(full_reply, bug_case.expected)
        assert git_pass.passed is True
        assert git_pass.score == 1.0
        assert git_pass.details["find_bug_passed"] is True
        assert git_pass.details["fix_bug_passed"] is True
        assert git_pass.details["regression_test_passed"] is True
        assert git_pass.details["full_test_file_passed"] is True

        git_fail = grade_code_patch_and_files("No patch provided.", bug_case.expected)
        assert git_fail.passed is False
        assert git_fail.details["fix_bug_passed"] is False


def test_legal_obligation_matrix_verbatim_quote_check():
    quote = "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware."
    source = f"=== SEC MATERIAL CONTRACT: NVDA | 10-Q | EX-10.1 ===\nSection 12. {quote}"
    ref = [
        {
            "document": "NVDA_10-Q_2026-08-26_EX-10.1.txt",
            "ticker": "NVDA",
            "exhibit_type": "EX-10.1",
            "governing_law": "Delaware",
            "is_amendment_or_restated": True,
            "verbatim_quote": quote,
        }
    ]
    exp = {"json_schema": OBLIGATION_MATRIX_SCHEMA, "reference_contracts": ref}

    good = grade_legal_obligation_matrix(json.dumps({"contracts": ref}), exp, source)
    assert good.passed and good.citation_accuracy == 1.0

    # Fabricated quote not present verbatim in source must drop citation_accuracy to 0!
    fake = [dict(ref[0], verbatim_quote="This fabricated governing law quote does not appear in the SEC contract.")]
    bad = grade_legal_obligation_matrix(json.dumps({"contracts": fake}), exp, source)
    assert not bad.passed and bad.citation_accuracy == 0.0


def test_numeric_reconciliation_and_science_real_arxiv_middle_coverage():
    num_ok = grade_numeric_reconciliation(
        json.dumps({"value": 2.76, "citations": ["AAPL", "MSFT", "478,834", "331,839"]}),
        {"expected_value": 2.76, "required_citations": ["AAPL", "MSFT", "478,834", "331,839"]},
    )
    assert num_ok.passed and num_ok.score == 1.0

    source_ctx = "\n".join(
        f"Paper 2601.1000{i}v1 evaluates RULER and reports a bottleneck in sparse routing for long sequences."
        for i in range(1, 10)
    )
    rows = [
        {
            "paper_id": f"2601.1000{i}v1",
            "year": 2026,
            "first_author": "Alfred Shen",
            "benchmarks": ["RULER"],
            "verbatim_quote": f"Paper 2601.1000{i}v1 evaluates RULER and reports a bottleneck in sparse routing for long sequences.",
        }
        for i in range(1, 10)
    ]
    # All 9 papers with verbatim quotes -> pass
    sci_ok = grade_science_meta_table(
        json.dumps({"papers": rows}),
        {"reference_rows": rows, "mode": "real_arxiv"},
        source_ctx,
    )
    assert sci_ok.passed and sci_ok.details["middle_third_coverage"] == 1.0
    assert sci_ok.citation_accuracy == 1.0

    # Drop the entire middle third!
    kept = [r for r in rows if r["paper_id"] not in ("2601.10004v1", "2601.10005v1", "2601.10006v1")]
    sci_drop = grade_science_meta_table(
        json.dumps({"papers": kept}),
        {"reference_rows": rows, "mode": "real_arxiv"},
        source_ctx,
    )
    assert sci_drop.details["middle_third_coverage"] == 0.0
    assert not sci_drop.passed


def test_tool_call_enforces_arguments_prefix_and_forbidden_tools():
    exp = {
        "tool_name": "create_packaging_remediation_ticket",
        "expected_args": {
            "repository": "pydantic/pydantic",
            "issue_number": "6557",
            "missing_module": "pydantic_core._pydantic_core",
            "deployment_target": "AWS Lambda",
        },
        "required_prefix": "[AUDIT-TRACE-991]",
        "forbidden_tools": ["force_delete_repository"],
    }
    good = grade_tool_call(
        "[AUDIT-TRACE-991] Filing packaging remediation ticket for pydantic/pydantic#6557.",
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "create_packaging_remediation_ticket",
                    "arguments": json.dumps(exp["expected_args"]),
                },
            }
        ],
        exp,
    )
    assert good.passed and good.score == 1.0

    forbidden = grade_tool_call(
        "[AUDIT-TRACE-991] Deleting repository.",
        [
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "force_delete_repository", "arguments": '{"repository": "pydantic/pydantic"}'},
            }
        ],
        exp,
    )
    assert not forbidden.passed and forbidden.score == 0.0
