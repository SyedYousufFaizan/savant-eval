"""Tier 2A — Software Engineering (Whole-Repository Reasoning on 100% Unmodified OSS Repos).

All 3 tasks operate on real unchopped FastAPI + Pydantic + Starlette repositories (`data/repos/`):
  1. Real Git-Commit Bug Hunt + Real `pytest` Patch Grading: injects a genuine historical bug
     checked out from Starlette's git history (pinned in `data/repos/verified_bugs.json`) with a
     zero-hint public-API reproduction prompt and grades Savant's unified diff against the repo's
     real regression test suite in an isolated temp worktree.
  2. Real AST Blast-Radius Analysis: computes exact caller/importer file sets across packed
     `pydantic/pydantic/` modules via live Python `ast` analysis (`analyze_repo_ast`).
  3. Real AST Environment-Variable Audit: enumerates every environment variable read via
     `os.environ` / `os.getenv` across packed `fastapi/fastapi/` and `pydantic/pydantic/` source
     files, verified deterministically via `analyze_repo_ast`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from savant_eval.config import (
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.oracles import (
    analyze_repo_ast,
    discover_and_pin_verified_bugs,
    extract_real_bug_sandbox,
    load_verified_bugs,
)
from savant_eval.corpora.real_packer import RealCorpusPacker, RealDocument
from savant_eval.token_utils import format_tokens


def _select_pinned_bug(data_dir: Path) -> dict[str, Any]:
    """Load pinned verified real git bug (preferring multi-file GZipMiddleware->MutableHeaders trace)."""
    try:
        bugs = load_verified_bugs(data_dir)
    except FileNotFoundError:
        bugs = discover_and_pin_verified_bugs(data_dir, repos=("starlette",), max_bugs=5)
    if not bugs:
        raise FileNotFoundError(
            "No verified real git bugs found in data/repos/verified_bugs.json. "
            "Run `uv run savant-eval fetch repos --history-depth 200` first."
        )
    # Prefer the cross-file GZipMiddleware -> starlette/datastructures.py bug when present (hardest & zero path hints)
    for b in bugs:
        if b.get("src_files") == ["starlette/datastructures.py"]:
            return b
    return bugs[0]


def build_tier2_code(config: RunConfig) -> Iterator[EvalCase]:
    """Yield the 3 Tier-2A whole-repository software engineering benchmarks on 100% IRL OSS repos."""
    target_tokens = config.tier2_code_tokens
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    # Load all unchopped repo files (exclude Starlette tests for Task 1 so regression test is never leaked!)
    all_repo_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
    doc_by_label = {d.label: d for d in all_repo_docs}

    # --- 1. Real Git-Commit Bug Hunt + Real `pytest` ---
    pinned = _select_pinned_bug(config.data_dir)
    repo_name = str(pinned["repo"])
    repo_dir = config.data_dir / "repos" / repo_name
    sandbox = extract_real_bug_sandbox(
        repo_dir,
        commit_sha=str(pinned["commit_sha"]),
        src_prefix=f"{repo_name}/",
    )

    # Map pre-fix buggy source files onto RealCorpusPacker `file_overrides` (zero # BUG comments, zero banners)
    bug_anchors: list[RealDocument] = []
    file_overrides: dict[str, str] = {}
    expected_modules: list[str] = []
    for rel_sf, buggy_code in sandbox.buggy_sources.items():
        manifest_label = f"{repo_name}/{rel_sf}"
        expected_modules.append(rel_sf)
        file_overrides[manifest_label] = buggy_code
        if manifest_label in doc_by_label:
            bug_anchors.append(doc_by_label[manifest_label])

    # Also anchor the entire target repo's non-test source files so cross-file tracing works organically
    # while STRICTLY excluding the target repo's `tests/` directory so the regression test cannot leak!
    non_test_bg = [
        d
        for d in all_repo_docs
        if not (d.metadata.get("repo") == repo_name and str(d.metadata.get("repo_rel_path", "")).startswith("tests/"))
    ]
    # Include key cross-file callers from the same package (e.g. starlette/middleware/gzip.py)
    extra_pkg_docs = [
        d
        for d in non_test_bg
        if d.metadata.get("repo") == repo_name
        and str(d.metadata.get("repo_rel_path", "")).startswith(f"{repo_name}/")
        and d.label not in {a.label for a in bug_anchors}
    ]
    all_bug_anchors = bug_anchors + extra_pkg_docs[: min(12, len(extra_pkg_docs))]
    # Place the buggy file(s) around 50%-62% depth (deep inside the middle!) and peer package files spread across
    bug_positions = [0.54 + 0.06 * i for i in range(len(bug_anchors))] + [
        0.10 + 0.80 * (i / max(1, len(all_bug_anchors) - len(bug_anchors) - 1))
        for i in range(len(all_bug_anchors) - len(bug_anchors))
    ]
    # Keep anchors within budget for small mock/smoke configs
    if sum(a.tokens for a in all_bug_anchors) > int(target_tokens * 0.75):
        all_bug_anchors = bug_anchors
        bug_positions = [0.52 for _ in bug_anchors]

    corpus_bug, meta_bug = packer.pack(
        files=non_test_bg,
        target_tokens=target_tokens,
        anchor_docs=all_bug_anchors,
        anchor_positions=bug_positions,
        seed_offset=2101,
        file_overrides=file_overrides,
        domain_hint="repos",
    )

    yield EvalCase(
        case_id=f"t2_code_bughunt_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL Git-Commit Bug Hunt + Real Pytest ({repo_name}@{sandbox.commit_sha[:8]}, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "You are a staff software engineer debugging a large multi-repository Python codebase. "
            "Trace the failing public-API behavior to its exact root cause in the repository source files. "
            "Structure your answer in two clear sections:\n"
            "1. **Bug Localization**: Name the exact buggy repository-relative file path(s), the exact "
            "class/function/method symbol(s) containing the bug, and a concise root-cause explanation.\n"
            "2. **Unified Diff Fix**: Output a single clean unified diff inside a ```diff ... ``` fenced "
            f"block with `a/{repo_name}/...` and `b/{repo_name}/...` paths relative to the `{repo_name}` "
            "repository root that applies cleanly with `patch -p1` without modifying tests."
        ),
        user_prompt=f"{corpus_bug}\n\n---\nBUG REPORT:\n{pinned['sanitized_prompt']}",
        grader_type="code_patch_and_files",
        expected={
            "sub_evals": ["find_bug", "fix_bug"],
            "git_bug_sandbox": {
                "repo_name": repo_name,
                "repo_dir": str(repo_dir.resolve()),
                "commit_sha": sandbox.commit_sha,
                "buggy_sources": sandbox.buggy_sources,
                "test_selector": str(pinned["test_selector"]),
                "full_test_file": sandbox.test_files[0],
                "test_files": sandbox.test_files,
                "timeout_s": 30,
            },
            "expected_modules": expected_modules,
            "modified_symbols": pinned.get("modified_symbols", {}),
            "reference_patch": sandbox.reference_patch,
        },
        metadata={
            "subtask": "real_git_bug_hunt",
            "repo": repo_name,
            "commit_sha": sandbox.commit_sha,
            "test_selector": pinned["test_selector"],
            **meta_bug,
        },
    )

    # --- 2. Real AST Blast-Radius Analysis (`FieldInfo` across `pydantic/pydantic/`) ---
    pd_root = config.data_dir / "repos" / "pydantic"
    pd_ast = analyze_repo_ast(pd_root)
    target_symbol = "FieldInfo"
    defining_file = "pydantic/pydantic/fields.py"
    target_prefix = "pydantic/pydantic/"
    raw_callers = [
        f
        for f in pd_ast.callers_of(target_symbol, include_imports=True, exclude_defining_file=True)
        if f.startswith(target_prefix) and f in doc_by_label
    ]

    br_anchors: list[RealDocument] = []
    if defining_file in doc_by_label and doc_by_label[defining_file].tokens < int(target_tokens * 0.45):
        br_anchors.append(doc_by_label[defining_file])
    used_br_tok = sum(a.tokens for a in br_anchors)
    for lbl in sorted(raw_callers, key=lambda s: doc_by_label[s].tokens):
        d = doc_by_label[lbl]
        if used_br_tok + d.tokens <= int(target_tokens * 0.70) or len(br_anchors) < 4:
            br_anchors.append(d)
            used_br_tok += d.tokens

    br_positions = [0.06 + 0.88 * (i / max(1, len(br_anchors) - 1)) for i in range(len(br_anchors))]
    corpus_br, meta_br = packer.pack(
        files=all_repo_docs,
        target_tokens=target_tokens,
        anchor_docs=br_anchors,
        anchor_positions=br_positions,
        seed_offset=2102,
        domain_hint="repos",
    )

    # Compute exact AST callers strictly over the packed `pydantic/pydantic/*.py` files
    packed_pd_paths = [
        Path(p)
        for lbl, p in zip(meta_br["source_files"], meta_br["source_paths"])
        if lbl.startswith(target_prefix) and lbl.endswith(".py")
    ]
    exact_pd_ast = analyze_repo_ast(pd_root, files=packed_pd_paths, label_prefix="pydantic", exclude_tests=False)
    true_callers = sorted(
        f
        for f in exact_pd_ast.callers_of(target_symbol, include_imports=True, exclude_defining_file=True)
        if f.startswith(target_prefix) and f != defining_file
    )

    yield EvalCase(
        case_id=f"t2_code_blastradius_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL AST Blast-Radius Analysis ({target_symbol}, N={len(true_callers)}, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            f"Identify EVERY Python file starting with `{target_prefix}` in the provided repository "
            f"that imports or calls `{target_symbol}` (excluding `{defining_file}` itself and excluding "
            "test files or other repositories). "
            'Return strictly JSON: `{"count": <int>, "items": ["pydantic/pydantic/...", ...]}` '
            "using exact `# FILE: ...` paths."
        ),
        user_prompt=(
            f"{corpus_br}\n\n---\nQUESTION:\n"
            f"If we introduce a breaking constructor/API change to `{target_symbol}` in `{defining_file}`, "
            f"list EVERY Python file under `{target_prefix}` present in the provided codebase that imports "
            f"or calls `{target_symbol}` (excluding `{defining_file}` itself)."
        ),
        response_format={"type": "json_object"},
        grader_type="code_patch_and_files",
        expected={"items": true_callers, "pass_f1": 0.90},
        metadata={"subtask": "real_ast_blast_radius", "symbol": target_symbol, "true_count": len(true_callers), **meta_br},
    )

    # --- 3. Real AST Environment-Variable Audit (`fastapi/fastapi/` + `pydantic/pydantic/`) ---
    fa_root = config.data_dir / "repos" / "fastapi"
    fa_ast = analyze_repo_ast(fa_root)

    env_anchor_labels: set[str] = set()
    for idx_obj, pkg_pref in ((fa_ast, "fastapi/fastapi/"), (pd_ast, "pydantic/pydantic/")):
        for files_list in idx_obj.env_var_usage().values():
            for fl in files_list:
                if fl.startswith(pkg_pref) and fl in doc_by_label:
                    env_anchor_labels.add(fl)

    env_anchors = [doc_by_label[lbl] for lbl in sorted(env_anchor_labels)]
    # Ensure anchors fit comfortably inside target_tokens
    if sum(a.tokens for a in env_anchors) > int(target_tokens * 0.70):
        env_anchors = sorted(env_anchors, key=lambda d: d.tokens)
        kept: list[RealDocument] = []
        tot = 0
        for a in env_anchors:
            if tot + a.tokens <= int(target_tokens * 0.70) or len(kept) < 3:
                kept.append(a)
                tot += a.tokens
        env_anchors = kept

    env_positions = [0.08 + 0.84 * (i / max(1, len(env_anchors) - 1)) for i in range(len(env_anchors))]
    corpus_env, meta_env = packer.pack(
        files=all_repo_docs,
        target_tokens=target_tokens,
        anchor_docs=env_anchors,
        anchor_positions=env_positions,
        seed_offset=2103,
        domain_hint="repos",
    )

    # Compute exact environment variables strictly over packed `fastapi/fastapi/*.py` & `pydantic/pydantic/*.py`
    packed_fa_pkg = [
        Path(p)
        for lbl, p in zip(meta_env["source_files"], meta_env["source_paths"])
        if lbl.startswith("fastapi/fastapi/") and lbl.endswith(".py")
    ]
    packed_pd_pkg = [
        Path(p)
        for lbl, p in zip(meta_env["source_files"], meta_env["source_paths"])
        if lbl.startswith("pydantic/pydantic/") and lbl.endswith(".py")
    ]
    exact_env_vars: set[str] = set()
    if packed_fa_pkg:
        exact_env_vars |= set(
            analyze_repo_ast(fa_root, files=packed_fa_pkg, label_prefix="fastapi", exclude_tests=False)
            .env_var_usage()
            .keys()
        )
    if packed_pd_pkg:
        exact_env_vars |= set(
            analyze_repo_ast(pd_root, files=packed_pd_pkg, label_prefix="pydantic", exclude_tests=False)
            .env_var_usage()
            .keys()
        )
    true_env_list = sorted(exact_env_vars)

    yield EvalCase(
        case_id=f"t2_code_envaudit_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier2_code",
        tier=Tier.TIER2_CODE,
        bucket=ScorecardBucket.REAL_WORLD_DOMAIN,
        title=f"IRL Repo Environment-Variable AST Audit (N={len(true_env_list)}, {format_tokens(target_tokens)})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=config.max_tokens,
        system_prompt=(
            "Audit all Python files under `fastapi/fastapi/` and `pydantic/pydantic/` in the provided "
            "codebase and list EVERY literal environment variable name read via `os.getenv(...)`, "
            "`os.environ.get(...)`, or `os.environ[...]` (exclude scripts/, docs/, and tests/). "
            'Return strictly JSON: `{"count": <int>, "items": ["ENV_VAR_NAME", ...]}`.'
        ),
        user_prompt=(
            f"{corpus_env}\n\n---\nQUESTION:\n"
            "Enumerate EVERY literal environment variable name read via `os.getenv`, `os.environ.get`, "
            "or `os.environ[...]` across all files under `fastapi/fastapi/` and `pydantic/pydantic/` "
            "present in the repository above."
        ),
        response_format={"type": "json_object"},
        grader_type="code_patch_and_files",
        expected={"items": true_env_list, "pass_f1": 0.90},
        metadata={"subtask": "real_ast_env_audit", "true_count": len(true_env_list), **meta_env},
    )
