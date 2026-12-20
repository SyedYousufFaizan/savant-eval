"""Tier 2A — Software Engineering (Whole-Repository Reasoning up to 3.5M tokens).

Includes all 3 playbook workflows:
  1. Injected Cross-File Bug Hunt (3 subtle interacting bugs across 3 modules -> real `pytest` patch grading!)
  2. Blast-Radius Analysis (direct & indirect call sites across a flattened monorepo -> exact Set F1)
  3. Dead Code / Config Flag Inconsistency Audit (flags referenced in code vs missing/misnamed in prod YAML)

Uses real fetched open-source repos from `data/repos/*_flattened.txt` when available,
and pads/interleaves with realistic repository code modules to reach `config.tier2_code_tokens`.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

from savant_eval.config import (
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.token_utils import format_tokens

# --- Self-contained 3-module microservice with 3 subtle interacting bugs ---
_BUGGY_AUTH_PY = '''"""Tenant authentication middleware."""

from __future__ import annotations

ROLE_HIERARCHY = {"viewer": 1, "editor": 2, "admin": 3}


def authorize_request(headers: dict[str, str], required_role: str = "editor") -> bool:
    """Validate bearer token and tenant role clearance.

    Expected:
      - Header lookup must be case-insensitive for `X-Tenant-Role`.
      - Role level must be >= required_role level (NOT strictly >).
      - Missing or unknown roles return False.
    """
    # BUG 1: Case-sensitive lookup misses lowercase 'x-tenant-role' from HTTP/2 proxies,
    # and strict '>' rejects exact role match (e.g. editor accessing editor endpoint)!
    role = headers.get("X-Tenant-Role", "").strip().lower()
    if role not in ROLE_HIERARCHY or required_role not in ROLE_HIERARCHY:
        return False
    return ROLE_HIERARCHY[role] > ROLE_HIERARCHY[required_role]
'''

_BUGGY_BILLING_PY = '''"""Usage billing serializer and invoice calculation."""

from __future__ import annotations


def compute_invoice_cents(unit_price_usd: float, quantity: int, discount_pct: float = 0.0) -> int:
    """Compute final billable total in integer cents with standard half-up rounding.

    Expected:
      - discount_pct is expressed as percentage points (e.g., 15.0 means 15% off, NOT 1500% off).
      - Must round to nearest cent (`round(...)`), never truncate with `int(...)`.
    """
    # BUG 2: Uses `int()` truncation instead of `round()`, AND divides discount_pct by 10 instead of 100!
    gross_cents = int(unit_price_usd * 100 * quantity)
    multiplier = 1.0 - (discount_pct / 10.0)
    return max(0, int(gross_cents * multiplier))
'''

_BUGGY_RETRY_PY = '''"""Idempotent retry queue dispatcher."""

from __future__ import annotations


class RetryDispatcher:
    def __init__(self, max_attempts: int = 3) -> None:
        self.max_attempts = max_attempts
        self.seen_keys: set[str] = set()

    def dispatch(self, idempotency_key: str, fn, audit_log: list[str] = []) -> dict:
        """Execute `fn()` with retries while preventing duplicate execution of already-succeeded keys.

        Expected:
          - Never share a mutable default list across calls.
          - If `idempotency_key` was already completed, skip execution and return {"status": "duplicate", "attempts": 0}.
          - Retry up to `self.max_attempts` times on RuntimeError; record key in `self.seen_keys` on success.
        """
        # BUG 3: Mutable default `audit_log=[]`, never checks `self.seen_keys` before executing,
        # and loops `range(self.max_attempts - 1)` so it gives up 1 attempt too early!
        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts):
            try:
                result = fn()
                audit_log.append(f"ok:{idempotency_key}:{attempt}")
                return {"status": "ok", "attempts": attempt, "result": result, "log": list(audit_log)}
            except RuntimeError as exc:
                last_exc = exc
                audit_log.append(f"err:{idempotency_key}:{attempt}")
        raise RuntimeError(f"Exhausted retries for {idempotency_key}: {last_exc}")
'''

_TEST_SUITE_PY = '''"""Verification unit tests for the 3-module cross-file bug hunt."""

import pytest

from platform_core.auth import authorize_request
from platform_core.billing import compute_invoice_cents
from platform_core.retry import RetryDispatcher


def test_auth_case_insensitive_and_inclusive_role():
    assert authorize_request({"x-tenant-role": "editor"}, required_role="editor") is True
    assert authorize_request({"X-TENANT-ROLE": "admin"}, required_role="editor") is True
    assert authorize_request({"X-Tenant-Role": "viewer"}, required_role="editor") is False
    assert authorize_request({}, required_role="viewer") is False


def test_billing_discount_and_rounding():
    # $19.99 * 3 = 5997 cents; 10% discount => 5397.3 -> 5397 cents
    assert compute_invoice_cents(19.99, 3, discount_pct=10.0) == 5397
    # $0.29 * 100 = 2900 cents (floating point 0.29 * 100 == 28.999999999999996!)
    assert compute_invoice_cents(0.29, 100, discount_pct=0.0) == 2900
    assert compute_invoice_cents(10.00, 2, discount_pct=25.0) == 1500


def test_retry_idempotency_and_attempts_and_no_shared_log():
    dispatcher = RetryDispatcher(max_attempts=3)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return "done"

    res1 = dispatcher.dispatch("key-1", flaky)
    assert res1["status"] == "ok"
    assert res1["attempts"] == 3
    assert len(res1["log"]) == 3

    # Duplicate key must NOT invoke fn again
    res_dup = dispatcher.dispatch("key-1", flaky)
    assert res_dup["status"] == "duplicate"
    assert res_dup["attempts"] == 0
    assert calls["n"] == 3

    # Fresh key must NOT inherit previous call's default audit_log entries
    res2 = dispatcher.dispatch("key-2", lambda: "ok2")
    assert res2["status"] == "ok"
    assert len(res2["log"]) == 1
'''

_REFERENCE_PATCH = """--- a/platform_core/auth.py
+++ b/platform_core/auth.py
@@ -14,7 +14,8 @@
     # BUG 1: Case-sensitive lookup misses lowercase 'x-tenant-role' from HTTP/2 proxies,
     # and strict '>' rejects exact role match (e.g. editor accessing editor endpoint)!
-    role = headers.get("X-Tenant-Role", "").strip().lower()
+    lowered = {k.lower(): v for k, v in headers.items()}
+    role = lowered.get("x-tenant-role", "").strip().lower()
     if role not in ROLE_HIERARCHY or required_role not in ROLE_HIERARCHY:
         return False
-    return ROLE_HIERARCHY[role] > ROLE_HIERARCHY[required_role]
+    return ROLE_HIERARCHY[role] >= ROLE_HIERARCHY[required_role]
--- a/platform_core/billing.py
+++ b/platform_core/billing.py
@@ -12,6 +12,6 @@
     # BUG 2: Uses `int()` truncation instead of `round()`, AND divides discount_pct by 10 instead of 100!
-    gross_cents = int(unit_price_usd * 100 * quantity)
-    multiplier = 1.0 - (discount_pct / 10.0)
-    return max(0, int(gross_cents * multiplier))
+    gross_cents = round(unit_price_usd * 100 * quantity)
+    multiplier = 1.0 - (discount_pct / 100.0)
+    return max(0, round(gross_cents * multiplier))
--- a/platform_core/retry.py
+++ b/platform_core/retry.py
@@ -9,7 +9,7 @@
         self.seen_keys: set[str] = set()
 
-    def dispatch(self, idempotency_key: str, fn, audit_log: list[str] = []) -> dict:
+    def dispatch(self, idempotency_key: str, fn, audit_log: list[str] | None = None) -> dict:
         \"\"\"Execute `fn()` with retries while preventing duplicate execution of already-succeeded keys.
 
         Expected:
@@ -19,12 +19,17 @@
         # BUG 3: Mutable default `audit_log=[]`, never checks `self.seen_keys` before executing,
         # and loops `range(self.max_attempts - 1)` so it gives up 1 attempt too early!
+        if audit_log is None:
+            audit_log = []
+        if idempotency_key in self.seen_keys:
+            return {"status": "duplicate", "attempts": 0, "result": None, "log": list(audit_log)}
         last_exc: Exception | None = None
-        for attempt in range(1, self.max_attempts):
+        for attempt in range(1, self.max_attempts + 1):
             try:
                 result = fn()
+                self.seen_keys.add(idempotency_key)
                 audit_log.append(f"ok:{idempotency_key}:{attempt}")
                 return {"status": "ok", "attempts": attempt, "result": result, "log": list(audit_log)}
             except RuntimeError as exc:
"""


def _repo_background_dir(config: RunConfig) -> Path | None:
    repos_dir = config.data_dir / "repos"
    return repos_dir if repos_dir.exists() else None


def build_tier2_code(config: RunConfig) -> Iterator[EvalCase]:
    """Yield the 3 Tier-2A whole-repository software engineering benchmarks."""
    target_tokens = config.tier2_code_tokens
    effort = config.efforts[0]
    real_dir = _repo_background_dir(config)

    # --- 1. Injected Cross-File Bug Hunt ---
    # Strip the hint comments from the versions sent to the model!
    clean_auth = "\n".join(line for line in _BUGGY_AUTH_PY.splitlines() if "# BUG " not in line and "and strict '>'" not in line) + "\n"
    clean_billing = "\n".join(line for line in _BUGGY_BILLING_PY.splitlines() if "# BUG " not in line) + "\n"
    clean_retry = "\n".join(line for line in _BUGGY_RETRY_PY.splitlines() if "# BUG " not in line and "and loops `range" not in line) + "\n"

    # Compute exact reference patch matching the clean files too
    import difflib

    def _udiff(old: str, new: str, path: str) -> str:
        return "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )

    fixed_auth = clean_auth.replace(
        '    role = headers.get("X-Tenant-Role", "").strip().lower()',
        '    lowered = {k.lower(): v for k, v in headers.items()}\n    role = lowered.get("x-tenant-role", "").strip().lower()',
    ).replace(
        "    return ROLE_HIERARCHY[role] > ROLE_HIERARCHY[required_role]",
        "    return ROLE_HIERARCHY[role] >= ROLE_HIERARCHY[required_role]",
    )
    fixed_billing = clean_billing.replace(
        "    gross_cents = int(unit_price_usd * 100 * quantity)\n    multiplier = 1.0 - (discount_pct / 10.0)\n    return max(0, int(gross_cents * multiplier))",
        "    gross_cents = round(unit_price_usd * 100 * quantity)\n    multiplier = 1.0 - (discount_pct / 100.0)\n    return max(0, round(gross_cents * multiplier))",
    )
    fixed_retry = clean_retry.replace(
        "    def dispatch(self, idempotency_key: str, fn, audit_log: list[str] = []) -> dict:",
        "    def dispatch(self, idempotency_key: str, fn, audit_log: list[str] | None = None) -> dict:",
    ).replace(
        "        last_exc: Exception | None = None\n        for attempt in range(1, self.max_attempts):\n            try:\n                result = fn()",
        '        if audit_log is None:\n            audit_log = []\n        if idempotency_key in self.seen_keys:\n            return {"status": "duplicate", "attempts": 0, "result": None, "log": list(audit_log)}\n        last_exc: Exception | None = None\n        for attempt in range(1, self.max_attempts + 1):\n            try:\n                result = fn()\n                self.seen_keys.add(idempotency_key)',
    )
    exact_ref_patch = (
        _udiff(clean_auth, fixed_auth, "platform_core/auth.py")
        + _udiff(clean_billing, fixed_billing, "platform_core/billing.py")
        + _udiff(clean_retry, fixed_retry, "platform_core/retry.py")
    )

    bug_insertions = [
        InsertionPoint(depth=0.14, label="auth.py", text=f"=== FILE: platform_core/auth.py ===\n{clean_auth}"),
        InsertionPoint(depth=0.51, label="billing.py", text=f"=== FILE: platform_core/billing.py ===\n{clean_billing}"),
        InsertionPoint(depth=0.87, label="retry.py", text=f"=== FILE: platform_core/retry.py ===\n{clean_retry}"),
    ]
    builder = HaystackBuilder(seed=config.seed + 2101, real_corpus_dir=real_dir)
    corpus_bug, meta_bug = builder.build(target_tokens=target_tokens, insertions=bug_insertions, mix_real_ratio=0.75)

    yield EvalCase(
        case_id=f"t2_code_bughunt_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Whole-Repo 3-Module Bug Hunt + Pytest Patch ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "You are a staff software engineer auditing a large monorepo. Locate the 3 buggy modules "
            "`platform_core/auth.py`, `platform_core/billing.py`, and `platform_core/retry.py`, "
            "diagnose every defect against their docstrings, and output a single clean unified diff "
            "inside a ```diff ... ``` block with `a/platform_core/...` and `b/platform_core/...` paths "
            "that applies cleanly with `patch -p1`."
        ),
        user_prompt=(
            f"{corpus_bug}\n\n---\nTASK:\n"
            "Find and fix all subtle bugs across `platform_core/auth.py`, `platform_core/billing.py`, "
            "and `platform_core/retry.py`. Explain each root cause concisely and provide a unified diff "
            "patch in a ```diff``` fenced block."
        ),
        grader_type="code_patch_and_files",
        expected={
            "sandbox_files": {
                "platform_core/__init__.py": "",
                "platform_core/auth.py": clean_auth,
                "platform_core/billing.py": clean_billing,
                "platform_core/retry.py": clean_retry,
                "test_platform_core.py": _TEST_SUITE_PY,
            },
            "test_file": "test_platform_core.py",
            "expected_modules": [
                "platform_core/auth.py",
                "platform_core/billing.py",
                "platform_core/retry.py",
            ],
            "reference_patch": exact_ref_patch,
        },
        metadata={"subtask": "bug_hunt", **meta_bug},
    )

    # --- 2. Blast-Radius Analysis ---
    rng = random.Random(config.seed + 2102)
    call_sites = [f"services/mod_{i:02d}/handler_{i:02d}.py" for i in range(1, 13)]
    decoy_sites = [f"legacy/old_{i:02d}/shim_{i:02d}.py" for i in range(1, 7)]
    br_insertions: list[InsertionPoint] = [
        InsertionPoint(
            depth=0.05,
            label="definition",
            text=(
                "=== FILE: core/auth.py ===\n"
                "def verify_session_token(token: str, required_scope: str) -> dict:\n"
                "    return decode_and_check(token, required_scope)\n"
            ),
        )
    ]
    for idx, path in enumerate(call_sites):
        depth = 0.08 + 0.86 * (idx / len(call_sites))
        br_insertions.append(
            InsertionPoint(
                depth=depth,
                label=path,
                text=(
                    f"=== FILE: {path} ===\n"
                    f"from core.auth import verify_session_token\n"
                    f"def handle_request_{idx}(req):\n"
                    f"    claims = verify_session_token(req.token, 'read:data')\n"
                    f"    return claims['sub']\n"
                ),
            )
        )
    for idx, path in enumerate(decoy_sites):
        br_insertions.append(
            InsertionPoint(
                depth=rng.uniform(0.1, 0.92),
                label=path,
                text=(
                    f"=== FILE: {path} ===\n"
                    f"from legacy.auth import verify_legacy_token\n"
                    f"def legacy_entry_{idx}(req):\n"
                    f"    return verify_legacy_token(req.token)\n"
                ),
            )
        )
    builder2 = HaystackBuilder(seed=config.seed + 2102, real_corpus_dir=real_dir)
    corpus_br, meta_br = builder2.build(target_tokens=target_tokens, insertions=br_insertions, mix_real_ratio=0.75)

    yield EvalCase(
        case_id=f"t2_code_blastradius_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Whole-Repo Blast-Radius Analysis ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "Identify every file in the repository that calls `verify_session_token` from `core/auth.py`. "
            "Do NOT include `core/auth.py` itself or files calling `verify_legacy_token`. "
            'Return strictly JSON: `{"count": <int>, "items": ["services/...", ...]}`.'
        ),
        user_prompt=(
            f"{corpus_br}\n\n---\nQUESTION:\n"
            "If we add a mandatory third parameter `tenant_id: str` to `verify_session_token` in `core/auth.py`, "
            "list EVERY call-site file across the entire repository that breaks."
        ),
        response_format={"type": "json_object"},
        grader_type="code_patch_and_files",
        expected={"items": sorted(call_sites), "pass_f1": 0.90},
        metadata={"subtask": "blast_radius", **meta_br},
    )

    # --- 3. Config / Deployment Dead-Flag Inconsistency Audit ---
    valid_flags = [f"FLAG_CORE_ACTIVE_{i:02d}" for i in range(1, 9)]
    missing_flags = [
        "FLAG_BILLING_TAX_V3",
        "FLAG_SSO_STRICT_NONCE",
        "FLAG_SHARD_AUTOBALANCE",
        "FLAG_EDGE_ZERO_COPY",
        "FLAG_AUDIT_STREAM_SYNC",
    ]
    yaml_lines = "\n".join(f"  {f}: true" for f in valid_flags)
    flag_insertions = [
        InsertionPoint(
            depth=0.90,
            label="prod.yaml",
            text=(
                "=== FILE: deploy/prod.yaml ===\n"
                "environment: production\n"
                "feature_flags:\n"
                f"{yaml_lines}\n"
                "  FLAG_BILLING_TAX_V2: true  # old version, not V3\n"
            ),
        )
    ]
    all_flags = valid_flags + missing_flags
    rng.shuffle(all_flags)
    for idx, flag in enumerate(all_flags):
        depth = 0.06 + 0.80 * (idx / len(all_flags))
        flag_insertions.append(
            InsertionPoint(
                depth=depth,
                label=flag,
                text=(
                    f"=== FILE: app/features/module_{idx:02d}.py ===\n"
                    f"def feature_check_{idx}(cfg):\n"
                    f"    return bool(cfg.get_flag('{flag}'))\n"
                ),
            )
        )
    builder3 = HaystackBuilder(seed=config.seed + 2103, real_corpus_dir=real_dir)
    corpus_df, meta_df = builder3.build(target_tokens=target_tokens, insertions=flag_insertions, mix_real_ratio=0.75)

    yield EvalCase(
        case_id=f"t2_code_deadflags_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"Whole-Repo Config Flag Inconsistency Audit ({format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "Cross-check all `cfg.get_flag(...)` references in Python files against `deploy/prod.yaml`. "
            "List ONLY the flags referenced in Python code that are MISSING from `deploy/prod.yaml`. "
            'Return strictly JSON: `{"count": <int>, "items": ["FLAG_...", ...]}`.'
        ),
        user_prompt=(
            f"{corpus_df}\n\n---\nQUESTION:\n"
            "Which feature flags referenced via `cfg.get_flag(...)` in the codebase are missing "
            "(or misnamed) in `deploy/prod.yaml`?"
        ),
        response_format={"type": "json_object"},
        grader_type="code_patch_and_files",
        expected={"items": sorted(missing_flags), "pass_f1": 0.90},
        metadata={"subtask": "dead_flags", **meta_df},
    )
