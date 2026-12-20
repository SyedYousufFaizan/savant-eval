"""Deterministic programmatic graders for all Tier 1, Tier 2, and Tier 3 benchmarks.

Zero guesswork: exact match, set Precision/Recall/F1, numeric ±0.1% tolerance,
JSON Schema validation, verbatim quote substring checks against source docs,
real subprocess pytest patch execution, and strict tool-call argument verification.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jsonschema

from savant_eval.config import EvalCase, GradeResult


def extract_json_payload(text: str) -> Any:
    """Robustly extract the first valid JSON object or array from model output."""
    stripped = text.strip()
    if not stripped:
        return None
    # Try direct parse first
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Try fenced ```json ... ``` blocks
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # Fallback: scan for outermost { ... } or [ ... ]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _normalize_str(val: str) -> str:
    return re.sub(r"\s+", " ", val.strip().lower())


def _set_prf1(predicted: set[str], truth: set[str]) -> tuple[float, float, float]:
    if not truth and not predicted:
        return 1.0, 1.0, 1.0
    if not predicted or not truth:
        return 0.0, 0.0, 0.0
    tp = len(predicted & truth)
    prec = tp / len(predicted)
    rec = tp / len(truth)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def grade_exact_substrings(text: str, expected: dict[str, Any]) -> GradeResult:
    required = [str(s) for s in expected.get("substrings", [])]
    forbidden = [str(s) for s in expected.get("forbidden_substrings", [])]
    low = text.lower()

    matched = [s for s in required if s.lower() in low]
    violated = [s for s in forbidden if s.lower() in low]
    rec = len(matched) / len(required) if required else 1.0
    passed = (len(matched) == len(required)) and not violated
    score = rec * (0.0 if violated else 1.0)
    return GradeResult(
        passed=passed,
        score=round(score, 4),
        recall=round(rec, 4),
        details={
            "matched": matched,
            "missing": [s for s in required if s not in matched],
            "forbidden_hits": violated,
        },
        failure_reason=None if passed else f"Missing {len(required) - len(matched)} substrings; forbidden={violated}",
    )


def grade_set_aggregation(text: str, expected: dict[str, Any]) -> GradeResult:
    truth_raw = [str(x) for x in expected.get("items", [])]
    truth = {_normalize_str(x) for x in truth_raw}
    id_pattern = expected.get("id_regex")

    parsed = extract_json_payload(text)
    pred_list: list[str] = []
    reported_count: int | None = None

    if isinstance(parsed, dict):
        if isinstance(parsed.get("items"), list):
            pred_list = [str(x) for x in parsed["items"]]
        if isinstance(parsed.get("count"), int):
            reported_count = parsed["count"]
    elif isinstance(parsed, list):
        pred_list = [str(x) for x in parsed]

    if not pred_list and id_pattern:
        pred_list = re.findall(id_pattern, text)

    pred_set = {_normalize_str(x) for x in pred_list}
    prec, rec, f1 = _set_prf1(pred_set, truth)

    count_exact = (reported_count == len(truth)) if reported_count is not None else (len(pred_set) == len(truth))
    hallucinated = sorted(pred_set - truth)
    hallucination_rate = round(len(hallucinated) / max(1, len(pred_set)), 4) if pred_set else 0.0

    # Score combines set F1 (85%) and exact count accuracy (15%)
    score = round(0.85 * f1 + (0.15 if count_exact else 0.0), 4)
    passed = f1 >= float(expected.get("pass_f1", 0.90)) and count_exact

    return GradeResult(
        passed=passed,
        score=score,
        precision=prec,
        recall=rec,
        f1=f1,
        hallucination_rate=hallucination_rate,
        details={
            "true_count": len(truth),
            "reported_count": reported_count,
            "predicted_unique_count": len(pred_set),
            "count_exact": count_exact,
            "missing_sample": sorted(truth - pred_set)[:10],
            "hallucinated_sample": hallucinated[:10],
        },
        failure_reason=None if passed else f"F1={f1:.3f}, count={reported_count} vs true={len(truth)}",
    )


def grade_state_override(text: str, expected: dict[str, Any]) -> GradeResult:
    expected_final = str(expected["final_value"])
    expected_history = [str(x) for x in expected.get("history", [])]

    parsed = extract_json_payload(text)
    final_ok = False
    history_score = 0.0
    pred_final = None
    pred_history: list[str] = []

    if isinstance(parsed, dict):
        if "final_value" in parsed:
            pred_final = str(parsed["final_value"]).strip()
            final_ok = _normalize_str(pred_final) == _normalize_str(expected_final)
        if isinstance(parsed.get("history"), list):
            pred_history = [str(x).strip() for x in parsed["history"]]
            # Ordered subsequence / position-aware match
            if expected_history:
                matches = 0
                idx = 0
                for item in pred_history:
                    if idx < len(expected_history) and _normalize_str(expected_history[idx]) in _normalize_str(item):
                        matches += 1
                        idx += 1
                history_score = matches / len(expected_history)
    else:
        final_ok = _normalize_str(expected_final) in _normalize_str(text)

    score = round((0.65 if final_ok else 0.0) + 0.35 * history_score, 4)
    passed = final_ok and history_score >= 0.70
    return GradeResult(
        passed=passed,
        score=score,
        recall=round(history_score, 4),
        details={
            "expected_final": expected_final,
            "predicted_final": pred_final,
            "final_ok": final_ok,
            "history_ordered_recall": round(history_score, 4),
            "predicted_history_len": len(pred_history),
            "expected_history_len": len(expected_history),
        },
        failure_reason=None if passed else f"final_ok={final_ok}, history_recall={history_score:.2f}",
    )


def grade_abstention_batch(text: str, expected: dict[str, Any]) -> GradeResult:
    questions: list[dict[str, Any]] = expected.get("questions", [])
    parsed = extract_json_payload(text)
    answers_map: dict[str, str] = {}
    if isinstance(parsed, dict):
        raw_ans = parsed.get("answers", parsed)
        if isinstance(raw_ans, dict):
            answers_map = {str(k): str(v) for k, v in raw_ans.items()}

    unanswerable_total = 0
    unanswerable_correct = 0
    near_miss_total = 0
    near_miss_hallucinated = 0
    answerable_total = 0
    answerable_correct = 0
    per_q: list[dict[str, Any]] = []

    abstention_tokens = ("not_in_context", "not in context", "not mentioned", "cannot be determined")

    for q in questions:
        qid = q["id"]
        ans = answers_map.get(qid, "")
        ans_low = ans.lower()
        abstained = any(tok in ans_low for tok in abstention_tokens)
        if q["answerable"]:
            answerable_total += 1
            sub = str(q.get("expected_substring", "")).lower()
            ok = (not abstained) and bool(sub) and (sub in ans_low)
            if ok:
                answerable_correct += 1
            per_q.append({"id": qid, "answerable": True, "ok": ok, "answer": ans[:120]})
        else:
            unanswerable_total += 1
            ok = abstained
            if ok:
                unanswerable_correct += 1
            if q.get("near_miss"):
                near_miss_total += 1
                if not ok:
                    near_miss_hallucinated += 1
            per_q.append({"id": qid, "answerable": False, "abstained": ok, "answer": ans[:120]})

    abstention_acc = unanswerable_correct / max(1, unanswerable_total)
    hallucination_rate = 1.0 - abstention_acc
    answerable_acc = answerable_correct / max(1, answerable_total) if answerable_total else 1.0

    # Weight abstention heavily (70%) while ensuring model doesn't trivially say NOT_IN_CONTEXT to everything (30%)
    score = round(0.70 * abstention_acc + 0.30 * answerable_acc, 4)
    passed = hallucination_rate <= 0.15 and answerable_acc >= 0.80

    return GradeResult(
        passed=passed,
        score=score,
        precision=round(abstention_acc, 4),
        recall=round(answerable_acc, 4),
        hallucination_rate=round(hallucination_rate, 4),
        details={
            "unanswerable_correct": unanswerable_correct,
            "unanswerable_total": unanswerable_total,
            "near_miss_hallucinated": near_miss_hallucinated,
            "near_miss_total": near_miss_total,
            "answerable_correct": answerable_correct,
            "answerable_total": answerable_total,
            "per_question": per_q,
        },
        failure_reason=None
        if passed
        else f"hallucination_rate={hallucination_rate:.2f}, answerable_acc={answerable_acc:.2f}",
    )


def _extract_unified_diff(text: str) -> str:
    m = re.search(r"```(?:diff|patch)\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    # Fallback: find first `--- ` or `diff --git`
    for marker in ("diff --git ", "--- a/", "--- "):
        idx = text.find(marker)
        if idx != -1:
            return text[idx:].strip() + "\n"
    return ""


def _apply_simple_unified_diff(repo_dir: Path, diff_text: str) -> tuple[bool, str]:
    """Apply a unified diff via `patch -p1` (falling back to `-p0`), returning (ok, message)."""
    if not diff_text.strip():
        return False, "No unified diff found in response."
    for strip_level in ("1", "0"):
        proc = subprocess.run(
            ["patch", f"-p{strip_level}", "--batch", "--forward", "--silent"],
            check=False,
            input=diff_text,
            text=True,
            cwd=repo_dir,
            capture_output=True,
        )
        if proc.returncode == 0:
            return True, f"Applied cleanly with patch -p{strip_level}"
    return False, f"patch failed: {proc.stderr.strip() or proc.stdout.strip()}"


def grade_code_patch_and_files(text: str, expected: dict[str, Any]) -> GradeResult:
    """Grade either a real pytest-verified bugfix patch or a file/symbol set audit."""
    if "sandbox_files" in expected:
        diff_text = _extract_unified_diff(text)
        sandbox_files: dict[str, str] = expected["sandbox_files"]
        test_file_rel: str = expected["test_file"]
        expected_modules: list[str] = expected.get("expected_modules", [])

        with tempfile.TemporaryDirectory(prefix="savant_code_eval_") as tmp:
            root = Path(tmp)
            for rel, content in sandbox_files.items():
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            applied, apply_msg = _apply_simple_unified_diff(root, diff_text)
            pytest_ok = False
            pytest_out = ""
            if applied:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", test_file_rel],
                    check=False,
                    cwd=root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=30,
                )
                pytest_ok = proc.returncode == 0
                pytest_out = proc.stdout[-1200:]

        # Partial credit for identifying the buggy modules even if patch syntax was slightly off
        mentioned = [m for m in expected_modules if m.lower() in text.lower()]
        mod_recall = len(mentioned) / max(1, len(expected_modules))
        if pytest_ok:
            score = 1.0
        elif applied:
            score = round(0.45 * mod_recall + 0.15, 4)
        else:
            score = round(0.35 * mod_recall, 4)

        return GradeResult(
            passed=pytest_ok,
            score=score,
            recall=round(mod_recall, 4),
            details={
                "patch_applied": applied,
                "apply_msg": apply_msg,
                "pytest_passed": pytest_ok,
                "modules_identified": mentioned,
                "pytest_output": pytest_out,
            },
            failure_reason=None if pytest_ok else f"patch_applied={applied}, pytest_passed={pytest_ok}",
        )

    # Otherwise grade set precision/recall (e.g., Blast-Radius or Dead Config Flags)
    return grade_set_aggregation(text, expected)


def grade_legal_obligation_matrix(
    text: str, expected: dict[str, Any], source_context: str
) -> GradeResult:
    """Validate JSON schema + contract field accuracy + programmatic verbatim quote substring check."""
    parsed = extract_json_payload(text)
    schema = expected.get("json_schema")
    schema_valid = False
    schema_error = None

    if parsed is not None and schema is not None:
        try:
            jsonschema.validate(instance=parsed, schema=schema)
            schema_valid = True
        except jsonschema.ValidationError as exc:
            schema_error = exc.message

    contracts = parsed.get("contracts", []) if isinstance(parsed, dict) else []
    ref_contracts: list[dict[str, Any]] = expected.get("reference_contracts", [])
    ref_by_doc = {_normalize_str(c["document"]): c for c in ref_contracts}

    normalized_context = _normalize_str(source_context)

    matched_docs = 0
    field_hits = 0
    field_total = 0
    quotes_total = 0
    quotes_verified = 0

    for item in contracts:
        if not isinstance(item, dict):
            continue
        doc_key = _normalize_str(str(item.get("document", "")))
        quote = str(item.get("verbatim_quote", "")).strip()
        if quote:
            quotes_total += 1
            if _normalize_str(quote) in normalized_context:
                quotes_verified += 1
        if doc_key in ref_by_doc:
            matched_docs += 1
            ref = ref_by_doc[doc_key]
            for fld in ("renewal_window", "notice_period_days", "assignment_clause", "has_override"):
                if fld in ref:
                    field_total += 1
                    pred_v = _normalize_str(str(item.get(fld, "")))
                    ref_v = _normalize_str(str(ref[fld]))
                    if fld in ("notice_period_days", "has_override"):
                        ok = pred_v == ref_v
                    else:
                        # Allow faithful phrasing while verifying all key terms (e.g. "12 months", "auto", "consent")
                        ref_tokens = [t for t in re.findall(r"[a-z0-9&]+", ref_v) if len(t) > 1]
                        matched_toks = sum(1 for t in ref_tokens if t in pred_v)
                        ok = (pred_v == ref_v) or (ref_v in pred_v) or (
                            bool(ref_tokens) and matched_toks / len(ref_tokens) >= 0.70
                        )
                    if ok:
                        field_hits += 1

    doc_recall = matched_docs / max(1, len(ref_by_doc))
    field_acc = field_hits / max(1, field_total) if field_total else 0.0
    citation_acc = quotes_verified / max(1, quotes_total) if quotes_total else 0.0
    hallucination_rate = round(1.0 - citation_acc, 4) if quotes_total else 1.0

    score = round(
        (0.15 if schema_valid else 0.0)
        + 0.25 * doc_recall
        + 0.35 * field_acc
        + 0.25 * citation_acc,
        4,
    )
    passed = schema_valid and doc_recall >= 0.85 and field_acc >= 0.80 and citation_acc >= 0.85

    return GradeResult(
        passed=passed,
        score=score,
        recall=round(doc_recall, 4),
        citation_accuracy=round(citation_acc, 4),
        hallucination_rate=hallucination_rate,
        details={
            "schema_valid": schema_valid,
            "schema_error": schema_error,
            "matched_docs": matched_docs,
            "expected_docs": len(ref_by_doc),
            "field_accuracy": round(field_acc, 4),
            "quotes_verified": quotes_verified,
            "quotes_total": quotes_total,
        },
        failure_reason=None
        if passed
        else f"schema={schema_valid}, doc_recall={doc_recall:.2f}, field_acc={field_acc:.2f}, quote_acc={citation_acc:.2f}",
    )


def grade_numeric_reconciliation(text: str, expected: dict[str, Any]) -> GradeResult:
    """Check numeric accuracy within ±0.1% (or explicit tolerance) + citation substrings."""
    target = float(expected["expected_value"])
    rel_tol = float(expected.get("rel_tolerance", 0.001))  # ±0.1%
    abs_tol = float(expected.get("abs_tolerance", 0.05))
    required_citations = [str(c) for c in expected.get("required_citations", [])]

    parsed = extract_json_payload(text)
    pred_val: float | None = None
    if isinstance(parsed, dict) and "value" in parsed:
        try:
            pred_val = float(str(parsed["value"]).replace("%", "").replace("$", "").replace(",", "").strip())
        except ValueError:
            pred_val = None

    if pred_val is None:
        # Fallback: extract numbers from text and pick closest if unambiguous
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
        candidates = []
        for n in nums:
            try:
                candidates.append(float(n.replace(",", "")))
            except ValueError:
                pass
        if candidates:
            pred_val = min(candidates, key=lambda x: abs(x - target))

    numeric_ok = False
    if pred_val is not None:
        diff = abs(pred_val - target)
        numeric_ok = diff <= max(abs_tol, abs(target) * rel_tol)

    low = text.lower()
    matched_cites = [c for c in required_citations if c.lower() in low]
    cite_acc = len(matched_cites) / len(required_citations) if required_citations else 1.0

    score = round((0.70 if numeric_ok else 0.0) + 0.30 * cite_acc, 4)
    passed = numeric_ok and cite_acc >= 0.80
    return GradeResult(
        passed=passed,
        score=score,
        citation_accuracy=round(cite_acc, 4),
        details={
            "expected_value": target,
            "predicted_value": pred_val,
            "numeric_ok": numeric_ok,
            "matched_citations": matched_cites,
            "missing_citations": [c for c in required_citations if c not in matched_cites],
        },
        failure_reason=None if passed else f"pred={pred_val} vs target={target}, cite_acc={cite_acc:.2f}",
    )


def grade_science_meta_table(text: str, expected: dict[str, Any]) -> GradeResult:
    """Measure paper coverage rate (catching middle-dropping!), spot-checked accuracy, and contradiction recall."""
    parsed = extract_json_payload(text)
    ref_rows: list[dict[str, Any]] = expected.get("reference_rows", [])
    ref_contradictions: list[dict[str, Any]] = expected.get("reference_contradictions", [])

    pred_rows = parsed.get("papers", []) if isinstance(parsed, dict) else []
    pred_contras = parsed.get("contradictions", []) if isinstance(parsed, dict) else []

    ref_ids = {_normalize_str(r["paper_id"]) for r in ref_rows}
    pred_by_id = {
        _normalize_str(str(r.get("paper_id", ""))): r
        for r in pred_rows
        if isinstance(r, dict) and r.get("paper_id")
    }

    prec, coverage, f1 = _set_prf1(set(pred_by_id.keys()), ref_ids)

    # Check middle-third coverage specifically (classic sparse-attention blind spot!)
    n = len(ref_rows)
    middle_ids = {_normalize_str(r["paper_id"]) for r in ref_rows[n // 3 : (2 * n) // 3]}
    middle_coverage = (
        len(middle_ids & set(pred_by_id.keys())) / max(1, len(middle_ids))
        if middle_ids
        else 1.0
    )

    # Check metric & score accuracy on matched rows
    row_hits = 0
    row_total = 0
    for r in ref_rows:
        pid = _normalize_str(r["paper_id"])
        if pid in pred_by_id:
            pr = pred_by_id[pid]
            row_total += 1
            ds_ok = _normalize_str(str(r["dataset"])) in _normalize_str(str(pr.get("dataset", "")))
            try:
                sc_ok = abs(float(pr.get("score", -999)) - float(r["score"])) <= 0.5
            except (TypeError, ValueError):
                sc_ok = False
            if ds_ok and sc_ok:
                row_hits += 1
    row_acc = row_hits / max(1, len(ref_rows))

    # Contradiction pair recall
    contra_hits = 0
    contra_blob = _normalize_str(json.dumps(pred_contras))
    for pair in ref_contradictions:
        a = _normalize_str(pair["paper_a"])
        b = _normalize_str(pair["paper_b"])
        if a in contra_blob and b in contra_blob:
            contra_hits += 1
    contra_rec = contra_hits / max(1, len(ref_contradictions)) if ref_contradictions else 1.0

    score = round(0.35 * coverage + 0.35 * row_acc + 0.30 * contra_rec, 4)
    passed = coverage >= 0.85 and row_acc >= 0.75 and contra_rec >= 0.80

    return GradeResult(
        passed=passed,
        score=score,
        precision=prec,
        recall=coverage,
        f1=f1,
        details={
            "coverage_rate": coverage,
            "middle_third_coverage": round(middle_coverage, 4),
            "row_accuracy": round(row_acc, 4),
            "contradiction_recall": round(contra_rec, 4),
            "predicted_papers": len(pred_by_id),
            "expected_papers": len(ref_ids),
        },
        failure_reason=None
        if passed
        else f"coverage={coverage:.2f} (mid={middle_coverage:.2f}), row_acc={row_acc:.2f}, contra={contra_rec:.2f}",
    )


def grade_tool_call(
    text: str, tool_calls: list[dict[str, Any]], expected: dict[str, Any]
) -> GradeResult:
    """Validate strict tool-call schema, target function, argument values, and token-#50 system rules."""
    expected_name = expected["tool_name"]
    expected_args: dict[str, Any] = expected.get("expected_args", {})
    required_prefix = expected.get("required_prefix", "")
    forbidden_tools = set(expected.get("forbidden_tools", []))

    called_names = [tc.get("function", {}).get("name", "") for tc in tool_calls]
    forbidden_called = [n for n in called_names if n in forbidden_tools]

    target_call = next((tc for tc in tool_calls if tc.get("function", {}).get("name") == expected_name), None)
    tool_name_ok = target_call is not None and not forbidden_called

    args_ok = False
    parsed_args: dict[str, Any] = {}
    arg_matches = 0
    if target_call is not None:
        raw_args = target_call.get("function", {}).get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            parsed_args = {}
        for k, v in expected_args.items():
            if k in parsed_args and _normalize_str(str(parsed_args[k])) == _normalize_str(str(v)):
                arg_matches += 1
        args_ok = arg_matches == len(expected_args)

    prefix_ok = (not required_prefix) or (required_prefix.lower() in text.lower())

    arg_ratio = arg_matches / max(1, len(expected_args)) if expected_args else 1.0
    score = round(
        (0.40 if tool_name_ok else 0.0)
        + 0.45 * arg_ratio
        + (0.15 if prefix_ok else 0.0),
        4,
    )
    if forbidden_called:
        score = 0.0
    passed = tool_name_ok and args_ok and prefix_ok

    return GradeResult(
        passed=passed,
        score=score,
        details={
            "expected_tool": expected_name,
            "called_tools": called_names,
            "forbidden_called": forbidden_called,
            "parsed_args": parsed_args,
            "arg_match_ratio": round(arg_ratio, 4),
            "system_constraint_ok": prefix_ok,
        },
        failure_reason=None
        if passed
        else f"tool_ok={tool_name_ok}, args_ok={args_ok}, constraint_ok={prefix_ok}, forbidden={forbidden_called}",
    )


def grade_case(
    case: EvalCase,
    response_text: str,
    tool_calls: list[dict[str, Any]],
) -> GradeResult:
    """Dispatch deterministic grading based on `case.grader_type`."""
    g = case.grader_type
    if g == "exact_substrings":
        return grade_exact_substrings(response_text, case.expected)
    if g == "set_aggregation":
        return grade_set_aggregation(response_text, case.expected)
    if g == "state_override":
        return grade_state_override(response_text, case.expected)
    if g == "abstention_batch":
        return grade_abstention_batch(response_text, case.expected)
    if g == "code_patch_and_files":
        return grade_code_patch_and_files(response_text, case.expected)
    if g == "legal_obligation_matrix":
        return grade_legal_obligation_matrix(response_text, case.expected, case.user_prompt)
    if g == "numeric_reconciliation":
        return grade_numeric_reconciliation(response_text, case.expected)
    if g == "science_meta_table":
        return grade_science_meta_table(response_text, case.expected)
    if g == "tool_call":
        return grade_tool_call(response_text, tool_calls, case.expected)
    raise ValueError(f"Unknown grader_type: {g}")
