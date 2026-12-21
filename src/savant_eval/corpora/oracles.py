"""Deterministic native ground-truth oracles over unmodified real-world corpora.

Provides 4 programmatic extractors (zero hand-written synthetic answers):
  1. Python AST Oracle (`analyze_repo_ast`): exact callers, import sites, subclasses,
     environment variables, function default values, and multi-hop cross-file chains.
  2. Real Git-Commit Bug Oracle (`extract_real_bug_sandbox` & `verify_bug_sandbox`):
     checks out genuine historical bugfix commits from `starlette` or `pydantic` with
     real pre-fix buggy source files and real `pytest` regression tests.
  3. SEC XBRL Numeric Oracle (`query_xbrl_ground_truth` & helpers): reads official
     `data/sec/xbrl/*.json` (`data.sec.gov/api/xbrl/companyfacts/`) for exact audited
     GAAP metrics, chronological quarterly/annual series, and YoY ratio comparisons.
  4. arXiv Metadata & Verbatim Oracle (`build_arxiv_ground_truth` & `load_verified_arxiv_figures`):
     extracts verified publication metadata, regex-confirmed benchmark mentions, and
     exact verbatim substring quotes directly from `data/arxiv/`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 1. Python AST Oracle (`analyze_repo_ast`)
# ---------------------------------------------------------------------------


@dataclass
class SymbolDefinition:
    """A real Python class or function definition extracted via `ast`."""

    file: str
    abs_path: Path
    name: str
    kind: str  # "class" | "function" | "async_function"
    lineno: int
    bases: list[str] = field(default_factory=list)
    defaults: dict[str, str] = field(default_factory=dict)
    decorators: list[str] = field(default_factory=list)


@dataclass
class MultiHopChain:
    """A real multi-file import/call/inheritance chain discovered via `ast`."""

    hops: list[dict[str, Any]]
    anchor_paths: list[Path]
    summary: str


@dataclass
class RepoASTIndex:
    """Deterministic AST index over a set of real Python files."""

    files_analyzed: list[str]
    definitions: list[SymbolDefinition]
    imports_by_symbol: dict[str, set[str]]
    calls_by_symbol: dict[str, set[str]]
    subclasses_by_base: dict[str, list[tuple[str, str]]]
    env_vars_by_name: dict[str, set[str]]
    exports_by_file: dict[str, list[str]]
    path_by_label: dict[str, Path]
    symbol_uses_by_def: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    def callers_of(self, symbol: str, *, include_imports: bool = True, exclude_defining_file: bool = True) -> list[str]:
        """Return sorted list of files that call (and optionally import) `symbol`."""
        hits = set(self.calls_by_symbol.get(symbol, set()))
        if include_imports:
            hits |= self.imports_by_symbol.get(symbol, set())
        if exclude_defining_file:
            def_files = {d.file for d in self.definitions if d.name == symbol}
            hits -= def_files
        return sorted(hits)

    def importers_of(self, symbol: str, *, exclude_defining_file: bool = True) -> list[str]:
        """Return sorted list of files that explicitly import `symbol`."""
        hits = set(self.imports_by_symbol.get(symbol, set()))
        if exclude_defining_file:
            def_files = {d.file for d in self.definitions if d.name == symbol}
            hits -= def_files
        return sorted(hits)

    def subclasses_of(self, base_name: str) -> list[dict[str, str]]:
        """Return sorted list of `{"file": ..., "class": ...}` inheriting from `base_name`."""
        rows = sorted(set(self.subclasses_by_base.get(base_name, [])))
        return [{"file": f, "class": c} for f, c in rows]

    def env_var_usage(self) -> dict[str, list[str]]:
        """Return `{ENV_VAR_NAME: [sorted_files...]}` across analyzed files."""
        return {k: sorted(v) for k, v in sorted(self.env_vars_by_name.items())}

    def functions_with_literal_defaults(self, min_default_len: int = 1) -> list[SymbolDefinition]:
        """Return real functions having non-trivial literal default argument values."""
        out: list[SymbolDefinition] = []
        for d in self.definitions:
            if d.kind in ("function", "async_function") and d.defaults:
                good = {
                    k: v
                    for k, v in d.defaults.items()
                    if v not in ("None", "True", "False", "''", '""', "0", "()", "Ellipsis", "...")
                    and len(v) >= min_default_len
                }
                if good:
                    out.append(
                        SymbolDefinition(
                            file=d.file,
                            abs_path=d.abs_path,
                            name=d.name,
                            kind=d.kind,
                            lineno=d.lineno,
                            bases=d.bases,
                            defaults=good,
                            decorators=d.decorators,
                        )
                    )
        return out

    def find_multihop_chains(self, min_hops: int = 3, max_chains: int = 5) -> list[MultiHopChain]:
        """Discover real cross-file symbol dependency chains spanning >= `min_hops` distinct files.

        Walks directed edges `(file_A, sym_A) -> (file_B, sym_B)` where `file_B != file_A`
        explicitly imports `sym_A` AND uses/calls/subclasses `sym_A` inside `sym_B`.
        """
        # Index unique public top-level definitions by symbol name
        defs_by_name: dict[str, list[SymbolDefinition]] = defaultdict(list)
        for d in self.definitions:
            if not d.name.startswith("_") and len(d.name) >= 4:
                defs_by_name[d.name].append(d)
        # Keep unambiguous single-file definitions so hops are 100% crisp and unambiguous
        unique_defs: dict[str, SymbolDefinition] = {
            name: dlist[0] for name, dlist in defs_by_name.items() if len(dlist) == 1
        }

        # Build reverse adjacency: sym_A -> list of (file_B, sym_B, relation)
        dependents: dict[str, list[tuple[SymbolDefinition, str]]] = defaultdict(list)
        for d in self.definitions:
            if d.name not in unique_defs:
                continue
            used = self.symbol_uses_by_def.get((d.file, d.name), set())
            for target_sym in sorted(used):
                if target_sym == d.name or target_sym not in unique_defs:
                    continue
                target_def = unique_defs[target_sym]
                if target_def.file == d.file:
                    continue
                # Must actually be imported in d.file to confirm true cross-file dependency
                if d.file not in self.imports_by_symbol.get(target_sym, set()):
                    continue
                rel = f"subclasses {target_sym}" if target_sym in d.bases else f"uses {target_sym}"
                dependents[target_sym].append((d, rel))

        chains: list[MultiHopChain] = []
        seen_file_tuples: set[tuple[str, ...]] = set()
        target_depth = max(3, min_hops)

        def _dfs(path_defs: list[tuple[SymbolDefinition, str]]) -> None:
            if len(chains) >= max_chains:
                return
            if len(path_defs) >= target_depth:
                files_sig = tuple(d.file for d, _ in path_defs)
                if files_sig not in seen_file_tuples:
                    seen_file_tuples.add(files_sig)
                    hops = [
                        {
                            "hop": idx + 1,
                            "file": d.file,
                            "symbol": d.name,
                            "kind": d.kind,
                            "relation": rel,
                            "lineno": d.lineno,
                            "defaults": d.defaults,
                        }
                        for idx, (d, rel) in enumerate(path_defs)
                    ]
                    chains.append(
                        MultiHopChain(
                            hops=hops,
                            anchor_paths=[d.abs_path for d, _ in path_defs],
                            summary=" -> ".join(f"{h['symbol']} ({h['file']})" for h in hops),
                        )
                    )
                return

            last_def = path_defs[-1][0]
            visited_files = {d.file for d, _ in path_defs}
            for next_def, rel in dependents.get(last_def.name, []):
                if next_def.file in visited_files:
                    continue
                _dfs([*path_defs, (next_def, rel)])
                if len(chains) >= max_chains:
                    return

        for sym_name in sorted(dependents):
            if len(chains) >= max_chains:
                break
            _dfs([(unique_defs[sym_name], "defines")])

        return chains


def _extract_attr_or_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _literal_repr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return repr(-node.operand.value)
    return None


def analyze_repo_ast(
    repo_root: Path,
    files: list[Path] | None = None,
    label_prefix: str | None = None,
    exclude_tests: bool = True,
) -> RepoASTIndex:
    """Parse real Python files via `ast` and build an exact deterministic symbol/call/subclass index.

    Pass `files` explicitly to restrict analysis to the exact subset of files packed into a prompt.
    """
    repo_root = Path(repo_root).resolve()
    prefix = label_prefix if label_prefix is not None else repo_root.name

    if files is not None:
        py_files = [Path(p).resolve() for p in files if Path(p).suffix == ".py" and Path(p).exists()]
    else:
        py_files = []
        for p in sorted(repo_root.rglob("*.py")):
            rel = p.relative_to(repo_root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(repo_root).parts):
                continue
            if exclude_tests and (rel.startswith(("tests/", "docs_src/")) or "/tests/" in rel):
                continue
            py_files.append(p.resolve())

    files_analyzed: list[str] = []
    definitions: list[SymbolDefinition] = []
    imports_by_symbol: dict[str, set[str]] = defaultdict(set)
    calls_by_symbol: dict[str, set[str]] = defaultdict(set)
    subclasses_by_base: dict[str, list[tuple[str, str]]] = defaultdict(list)
    env_vars_by_name: dict[str, set[str]] = defaultdict(set)
    exports_by_file: dict[str, list[str]] = {}
    path_by_label: dict[str, Path] = {}
    symbol_uses_by_def: dict[tuple[str, str], set[str]] = {}

    for p in py_files:
        try:
            rel = p.relative_to(repo_root).as_posix()
            label = f"{prefix}/{rel}" if prefix else rel
        except ValueError:
            label = p.name

        try:
            src = p.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src, filename=str(p))
        except (OSError, SyntaxError, ValueError):
            continue

        files_analyzed.append(label)
        path_by_label[label] = p

        # Top-level __all__ exports
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                        exports = [
                            elt.value
                            for elt in stmt.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        exports_by_file[label] = exports

            if isinstance(stmt, ast.ClassDef):
                bases = [b for b in (_extract_attr_or_name(x) for x in stmt.bases) if b]
                decs = [d for d in (_extract_attr_or_name(x) for x in stmt.decorator_list) if d]
                definitions.append(
                    SymbolDefinition(
                        file=label,
                        abs_path=p,
                        name=stmt.name,
                        kind="class",
                        lineno=stmt.lineno,
                        bases=bases,
                        decorators=decs,
                    )
                )
                for b in bases:
                    subclasses_by_base[b].append((label, stmt.name))
                used_syms = {
                    n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)
                } | set(bases)
                symbol_uses_by_def[(label, stmt.name)] = used_syms

            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults_map: dict[str, str] = {}
                pos_args = stmt.args.args
                pos_defs = stmt.args.defaults
                if pos_defs:
                    for arg_node, def_node in zip(pos_args[-len(pos_defs) :], pos_defs):
                        lit = _literal_repr(def_node)
                        if lit is not None:
                            defaults_map[arg_node.arg] = lit
                for arg_node, def_node in zip(stmt.args.kwonlyargs, stmt.args.kw_defaults):
                    if def_node is not None:
                        lit = _literal_repr(def_node)
                        if lit is not None:
                            defaults_map[arg_node.arg] = lit
                decs = [d for d in (_extract_attr_or_name(x) for x in stmt.decorator_list) if d]
                definitions.append(
                    SymbolDefinition(
                        file=label,
                        abs_path=p,
                        name=stmt.name,
                        kind="async_function" if isinstance(stmt, ast.AsyncFunctionDef) else "function",
                        lineno=stmt.lineno,
                        defaults=defaults_map,
                        decorators=decs,
                    )
                )
                symbol_uses_by_def[(label, stmt.name)] = {
                    n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)
                }

        # Full-tree walk for imports, call sites, and environment variable reads
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        imports_by_symbol[alias.name].add(label)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports_by_symbol[alias.name.split(".")[0]].add(label)
            elif isinstance(node, ast.Call):
                callee = _extract_attr_or_name(node.func)
                if callee:
                    calls_by_symbol[callee].add(label)
                # Detect os.getenv("VAR") / os.environ.get("VAR")
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("getenv", "get"):
                    is_env = (
                        node.func.attr == "getenv"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                    ) or (
                        node.func.attr == "get"
                        and isinstance(node.func.value, ast.Attribute)
                        and node.func.value.attr == "environ"
                    )
                    if is_env and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        env_vars_by_name[node.args[0].value].add(label)
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "environ"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                # Detect os.environ["VAR"]
                env_vars_by_name[node.slice.value].add(label)

    return RepoASTIndex(
        files_analyzed=files_analyzed,
        definitions=definitions,
        imports_by_symbol=dict(imports_by_symbol),
        calls_by_symbol=dict(calls_by_symbol),
        subclasses_by_base=dict(subclasses_by_base),
        env_vars_by_name=dict(env_vars_by_name),
        exports_by_file=exports_by_file,
        path_by_label=path_by_label,
        symbol_uses_by_def=symbol_uses_by_def,
    )


# ---------------------------------------------------------------------------
# 2. Real Git-Commit Bug Oracle (`extract_real_bug_sandbox`)
# ---------------------------------------------------------------------------


@dataclass
class RealBugSandbox:
    """A genuine historical bugfix commit extracted from a real cloned OSS git repository."""

    repo_name: str
    repo_dir: Path
    commit_sha: str
    parent_sha: str
    commit_title: str
    commit_body: str
    src_files: list[str]
    test_files: list[str]
    buggy_sources: dict[str, str]  # repo-relative path -> pre-fix buggy source
    fixed_sources: dict[str, str]  # repo-relative path -> post-fix fixed source
    test_sources: dict[str, str]   # repo-relative path -> post-fix regression test file
    reference_patch: str           # exact `git diff parent..commit -- <src_files>`


def _git_run(repo_dir: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def extract_real_bug_sandbox(
    repo_dir: Path,
    commit_sha: str | None = None,
    src_prefix: str | None = None,
    max_scan: int = 120,
) -> RealBugSandbox:
    """Extract a real self-contained historical bugfix commit from `repo_dir`.

    If `commit_sha` is omitted, scans recent git history for a clean 1-2 source file + 1-2 test file
    bugfix commit whose parent commit exists in the local shallow history.
    """
    repo_dir = Path(repo_dir).resolve()
    if not (repo_dir / ".git").exists():
        raise FileNotFoundError(
            f"Git repository not found at {repo_dir}. Run `uv run savant-eval fetch repos` first."
        )

    repo_name = repo_dir.name
    prefix = src_prefix or f"{repo_name}/"

    selected_sha = commit_sha
    selected_src: list[str] = []
    selected_tests: list[str] = []

    if selected_sha is None:
        log_lines = _git_run(repo_dir, "log", f"-n{max_scan}", "--pretty=format:%H|%s").splitlines()
        keywords = ("fix", "bug", "preserve", "sort ", "include ", "allow", "prevent", "handle", "correct")
        for line in log_lines:
            if "|" not in line:
                continue
            sha, title = line.split("|", 1)
            low = title.lower()
            if not any(k in low for k in keywords):
                continue
            # Ensure parent exists (not shallow boundary)
            try:
                _git_run(repo_dir, "rev-parse", "--verify", f"{sha}^")
            except subprocess.CalledProcessError:
                continue
            changed = _git_run(repo_dir, "show", "--name-only", "--pretty=format:", sha).strip().splitlines()
            srcs = [f for f in changed if f.startswith(prefix) and f.endswith(".py")]
            tests = [f for f in changed if f.startswith("tests/") and f.endswith(".py")]
            if 1 <= len(srcs) <= 2 and 1 <= len(tests) <= 2:
                # Ensure all src files existed in parent (not brand-new modules)
                ok_in_parent = True
                for sf in srcs:
                    try:
                        _git_run(repo_dir, "cat-file", "-e", f"{sha}^:{sf}")
                    except subprocess.CalledProcessError:
                        ok_in_parent = False
                        break
                if ok_in_parent:
                    selected_sha = sha
                    selected_src = srcs
                    selected_tests = tests
                    break
        if selected_sha is None:
            raise RuntimeError(
                f"Could not find a self-contained bugfix commit in the last {max_scan} commits of {repo_dir}. "
                "Try `uv run savant-eval fetch repos --history-depth 300`."
            )
    else:
        changed = _git_run(repo_dir, "show", "--name-only", "--pretty=format:", selected_sha).strip().splitlines()
        selected_src = [f for f in changed if f.startswith(prefix) and f.endswith(".py")]
        selected_tests = [f for f in changed if f.startswith("tests/") and f.endswith(".py")]
        if not selected_src or not selected_tests:
            raise ValueError(f"Commit {selected_sha} does not touch both `{prefix}*.py` and `tests/*.py`.")

    parent_sha = _git_run(repo_dir, "rev-parse", f"{selected_sha}^").strip()
    commit_title = _git_run(repo_dir, "show", "-s", "--format=%s", selected_sha).strip()
    commit_body = _git_run(repo_dir, "show", "-s", "--format=%b", selected_sha).strip()

    buggy_sources = {sf: _git_run(repo_dir, "show", f"{parent_sha}:{sf}") for sf in selected_src}
    fixed_sources = {sf: _git_run(repo_dir, "show", f"{selected_sha}:{sf}") for sf in selected_src}
    test_sources = {tf: _git_run(repo_dir, "show", f"{selected_sha}:{tf}") for tf in selected_tests}
    reference_patch = _git_run(repo_dir, "diff", parent_sha, selected_sha, "--", *selected_src)

    return RealBugSandbox(
        repo_name=repo_name,
        repo_dir=repo_dir,
        commit_sha=selected_sha,
        parent_sha=parent_sha,
        commit_title=commit_title,
        commit_body=commit_body,
        src_files=selected_src,
        test_files=selected_tests,
        buggy_sources=buggy_sources,
        fixed_sources=fixed_sources,
        test_sources=test_sources,
        reference_patch=reference_patch,
    )


def verify_bug_sandbox(
    sandbox: RealBugSandbox,
    timeout_s: int = 30,
    test_selector: str | None = None,
) -> dict[str, Any]:
    """Verify in an isolated temp copy that `pytest` FAILS on buggy pre-fix code and PASSES with `reference_patch`."""
    with tempfile.TemporaryDirectory(prefix=f"savant_git_verify_{sandbox.repo_name}_") as td:
        work_dir = Path(td) / sandbox.repo_name
        # Archive the repo cleanly at the fixed commit (fast, no .git bloat)
        tar_proc = subprocess.run(
            ["git", "-C", str(sandbox.repo_dir), "archive", sandbox.commit_sha],
            check=True,
            capture_output=True,
        )
        work_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-x", "-C", str(work_dir)], input=tar_proc.stdout, check=True)

        # Synthesize gitignored hatch-vcs `_version.py` if the archived repo imports it
        pkg_init = work_dir / sandbox.repo_name / "__init__.py"
        ver_file = work_dir / sandbox.repo_name / "_version.py"
        if pkg_init.exists() and not ver_file.exists() and "_version" in pkg_init.read_text(encoding="utf-8", errors="ignore"):
            ver_file.write_text('__version__ = "0.0.0.dev0"\n', encoding="utf-8")

        # Revert ONLY the buggy source files to pre-fix state
        for rel_path, buggy_code in sandbox.buggy_sources.items():
            (work_dir / rel_path).write_text(buggy_code, encoding="utf-8")

        full_env = {**os.environ, "PYTHONPATH": str(work_dir)}
        targets = [test_selector] if test_selector else list(sandbox.test_files)
        pytest_cmd = [sys.executable, "-m", "pytest", "-q", "-o", "filterwarnings=default", *targets]

        # 1) Run real pytest before patch -> MUST fail
        t0 = time.monotonic()
        try:
            pre = subprocess.run(
                pytest_cmd,
                check=False,
                cwd=str(work_dir),
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            pre_tb_no = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", "-o", "filterwarnings=default", *targets],
                check=False,
                cwd=str(work_dir),
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            pre_tb_line = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "-o", "filterwarnings=default", *targets],
                check=False,
                cwd=str(work_dir),
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"verified": False, "error": f"pre-fix pytest timed out after {timeout_s}s"}
        pre_elapsed = round(time.monotonic() - t0, 3)

        # 2) Apply reference_patch with `patch -p1` -> MUST pass
        patch_proc = subprocess.run(
            ["patch", "-p1", "--batch", "--forward"],
            check=False,
            input=sandbox.reference_patch,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        t1 = time.monotonic()
        try:
            post = subprocess.run(
                pytest_cmd,
                check=False,
                cwd=str(work_dir),
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"verified": False, "error": f"post-fix pytest timed out after {timeout_s}s"}
        post_elapsed = round(time.monotonic() - t1, 3)

        # Extract strictly assertion mismatch lines (zero file paths, zero line numbers, zero stack frames)
        mismatch_lines = [
            line.strip()
            for line in pre_tb_line.stdout.splitlines()
            if line.lstrip().startswith("E ")
        ]
        # Strip any file paths / line numbers from --tb=no summary line
        tb_no_clean = [
            re.sub(r"tests/[^\s:]+\.py::\S+\s*-?\s*", "", line).strip()
            for line in pre_tb_no.stdout.splitlines()
            if line.strip().startswith(("FAILED", "1 failed", "2 failed"))
        ]

        return {
            "verified": pre.returncode != 0 and patch_proc.returncode == 0 and post.returncode == 0,
            "pre_fix_failed": pre.returncode != 0,
            "patch_applied": patch_proc.returncode == 0,
            "post_fix_passed": post.returncode == 0,
            "pre_elapsed_s": pre_elapsed,
            "post_elapsed_s": post_elapsed,
            "pre_tail": pre.stdout[-300:] or pre.stderr[-300:],
            "post_tail": post.stdout[-300:] or post.stderr[-300:],
            "sanitized_failure_mismatch": "\n".join(mismatch_lines[:10] or tb_no_clean[:3]),
            "tb_no_summary": "\n".join(tb_no_clean[:3]),
        }


def _extract_modified_ast_symbols(source_code: str, diff_text: str, rel_path: str) -> list[str]:
    """Identify which top-level classes/functions in `rel_path` overlap modified hunk line ranges."""
    changed_lines: set[int] = set()
    in_file = False
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            in_file = line[6:].strip() == rel_path
            continue
        if in_file and line.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2) or "1")
                for ln in range(start, start + max(1, count)):
                    changed_lines.add(ln)
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []
    hits: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            if any(node.lineno <= ln <= end_ln for ln in changed_lines):
                hits.append(node.name)
                if isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            sub_end = getattr(sub, "end_lineno", sub.lineno) or sub.lineno
                            if any(sub.lineno <= ln <= sub_end for ln in changed_lines):
                                hits.append(f"{node.name}.{sub.name}")
    return sorted(set(hits))


def _extract_regression_test_repro(
    parent_test_src: str | None,
    fixed_test_src: str,
) -> tuple[str | None, str]:
    """Find a newly added/modified `test_*` function and build a zero-hint public-API repro snippet."""
    try:
        fixed_tree = ast.parse(fixed_test_src)
    except SyntaxError:
        return None, ""
    parent_funcs: dict[str, str] = {}
    if parent_test_src:
        try:
            parent_tree = ast.parse(parent_test_src)
            for node in parent_tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    seg = ast.get_source_segment(parent_test_src, node)
                    if seg:
                        parent_funcs[node.name] = seg
        except SyntaxError:
            pass

    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    target_src = ""
    for node in fixed_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            seg = ast.get_source_segment(fixed_test_src, node) or ""
            if node.name not in parent_funcs:
                target_node = node
                target_src = seg
                break
            if seg != parent_funcs[node.name] and target_node is None:
                target_node = node
                target_src = seg

    if target_node is None or not target_src:
        return None, ""

    # Collect only public-API imports needed by the reproduction snippet (no internal file paths or comments)
    used_names = {n.id for n in ast.walk(target_node) if isinstance(n, ast.Name)}
    import_lines: list[str] = []
    for node in fixed_tree.body:
        if isinstance(node, ast.ImportFrom):
            # Keep only public package imports (skip private `_...` modules)
            mod = node.module or ""
            if any(part.startswith("_") for part in mod.split(".")):
                continue
            kept = [a.name for a in node.names if (a.asname or a.name) in used_names]
            if kept:
                import_lines.append(f"from {mod} import {', '.join(kept)}")
        elif isinstance(node, ast.Import):
            kept = [a.name for a in node.names if (a.asname or a.name.split(".")[0]) in used_names]
            if kept:
                import_lines.append(f"import {', '.join(kept)}")

    # Strip inline comments from test snippet so zero hints leak
    clean_body_lines = [
        re.sub(r"\s+#.*$", "", line)
        for line in target_src.splitlines()
        if not line.lstrip().startswith("#")
    ]
    repro = "\n".join([*import_lines, "", *clean_body_lines]).strip()
    return target_node.name, repro


def discover_and_pin_verified_bugs(
    data_dir: Path,
    repos: tuple[str, ...] = ("starlette",),
    max_bugs: int = 5,
    max_scan: int = 200,
    max_pytest_s: float = 5.0,
    hard_timeout_s: int = 30,
) -> list[dict[str, Any]]:
    """Scan local git history, pre-verify candidates in isolated temp worktrees, and pin `verified_bugs.json`.

    Every pinned bug is verified offline (`pre_fix_failed=True`, `post_fix_passed=True`, runtime `< max_pytest_s`)
    and stores a zero-hint sanitized reproduction prompt (no commit message, no PR title, no internal file paths,
    no line numbers, no stack frames).
    """
    repos_root = Path(data_dir) / "repos"
    pinned: list[dict[str, Any]] = []

    for repo_name in repos:
        repo_dir = repos_root / repo_name
        if not (repo_dir / ".git").exists():
            continue
        prefix = f"{repo_name}/"
        log_lines = _git_run(repo_dir, "log", f"-n{max_scan}", "--pretty=format:%H|%s").splitlines()
        keywords = ("fix", "bug", "preserve", "sort ", "include ", "allow", "prevent", "handle", "correct")

        for line in log_lines:
            if len(pinned) >= max_bugs:
                break
            if "|" not in line:
                continue
            sha, title = line.split("|", 1)
            if not any(k in title.lower() for k in keywords):
                continue
            try:
                _git_run(repo_dir, "rev-parse", "--verify", f"{sha}^")
            except subprocess.CalledProcessError:
                continue

            changed = _git_run(repo_dir, "show", "--name-only", "--pretty=format:", sha).strip().splitlines()
            srcs = [f for f in changed if f.startswith(prefix) and f.endswith(".py")]
            tests = [f for f in changed if f.startswith("tests/") and f.endswith(".py")]
            if not (1 <= len(srcs) <= 2 and len(tests) == 1):
                continue

            # Ensure all src files existed before the commit
            if any(
                subprocess.run(
                    ["git", "-C", str(repo_dir), "cat-file", "-e", f"{sha}^:{sf}"],
                    check=False,
                    capture_output=True,
                ).returncode
                != 0
                for sf in srcs
            ):
                continue

            sandbox = extract_real_bug_sandbox(repo_dir, commit_sha=sha, src_prefix=prefix)
            test_file = sandbox.test_files[0]
            try:
                parent_test_src = _git_run(repo_dir, "show", f"{sandbox.parent_sha}:{test_file}")
            except subprocess.CalledProcessError:
                parent_test_src = None
            fixed_test_src = sandbox.test_sources[test_file]
            test_func, repro_snippet = _extract_regression_test_repro(parent_test_src, fixed_test_src)
            if not test_func or not repro_snippet:
                continue

            selector = f"{test_file}::{test_func}"
            ver = verify_bug_sandbox(sandbox, timeout_s=hard_timeout_s, test_selector=selector)
            if not ver.get("verified"):
                continue
            if ver.get("post_elapsed_s", 999.0) >= max_pytest_s:
                continue

            # Extract ground-truth modified AST symbols per source file
            modified_symbols: dict[str, list[str]] = {}
            for sf in sandbox.src_files:
                modified_symbols[sf] = _extract_modified_ast_symbols(
                    sandbox.fixed_sources[sf], sandbox.reference_patch, sf
                )

            sanitized_prompt = (
                "The following public-API reproduction test currently FAILS against the repository source code:\n\n"
                f"```python\n{repro_snippet}\n```\n\n"
                "Observed failure mismatch (`pytest --tb=no`):\n"
                f"```\n{ver['sanitized_failure_mismatch']}\n```\n\n"
                "Locate the root cause inside the repository source code above and provide a clean unified diff "
                "patch (inside a ```diff ... ``` block with `a/...` and `b/...` paths relative to the repository root) "
                "that fixes the defect without modifying tests."
            )

            pinned.append(
                {
                    "repo": repo_name,
                    "commit_sha": sandbox.commit_sha,
                    "parent_sha": sandbox.parent_sha,
                    "src_files": sandbox.src_files,
                    "test_file": test_file,
                    "test_func": test_func,
                    "test_selector": selector,
                    "modified_symbols": modified_symbols,
                    "pre_elapsed_s": ver["pre_elapsed_s"],
                    "post_elapsed_s": ver["post_elapsed_s"],
                    "sanitized_failure_mismatch": ver["sanitized_failure_mismatch"],
                    "repro_snippet": repro_snippet,
                    "sanitized_prompt": sanitized_prompt,
                }
            )

    out_path = repos_root / "verified_bugs.json"
    out_path.write_text(
        json.dumps({"total_verified_bugs": len(pinned), "bugs": pinned}, indent=2),
        encoding="utf-8",
    )
    return pinned


def load_verified_bugs(data_dir: Path) -> list[dict[str, Any]]:
    """Load pinned verified bugs from `data/repos/verified_bugs.json`."""
    p = Path(data_dir) / "repos" / "verified_bugs.json"
    if not p.exists():
        raise FileNotFoundError(
            f"Verified bugs index not found at {p}. "
            "Run `discover_and_pin_verified_bugs(Path('data'))` first."
        )
    return list(json.loads(p.read_text(encoding="utf-8")).get("bugs", []))


# ---------------------------------------------------------------------------
# 3. SEC XBRL Numeric Oracle (`query_xbrl_ground_truth`)
# ---------------------------------------------------------------------------

XBRL_METRIC_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "cost_of_revenue": (
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
    ),
    "rd_expense": ("ResearchAndDevelopmentExpense",),
    "net_income": ("NetIncomeLoss",),
    "diluted_eps": ("EarningsPerShareDiluted",),
    "assets": ("Assets",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "shares_diluted": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}

_INSTANT_METRICS = {"assets", "cash", "long_term_debt"}


@dataclass
class XBRLFact:
    """Single audited GAAP fact extracted from official SEC XBRL JSON."""

    ticker: str
    entity_name: str
    metric: str
    tag: str
    fy: int
    fp: str
    form: str
    start: str | None
    end: str
    filed: str
    val: float
    unit: str
    accn: str


def _parse_iso_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _load_xbrl_json(data_dir: Path, ticker: str) -> dict[str, Any]:
    xbrl_dir = Path(data_dir) / "sec" / "xbrl"
    matches = sorted(xbrl_dir.glob(f"{ticker.upper()}_CIK*.json")) if xbrl_dir.exists() else []
    if not matches:
        raise FileNotFoundError(
            f"XBRL companyfacts JSON for {ticker.upper()} not found in {xbrl_dir}. "
            "Run `uv run savant-eval fetch xbrl` first."
        )
    return json.loads(matches[0].read_text(encoding="utf-8"))


def query_xbrl_ground_truth(
    data_dir: Path,
    ticker: str,
    metric: str,
    form: str = "10-K",
    limit: int = 8,
) -> list[XBRLFact]:
    """Query audited SEC XBRL facts for `(ticker, metric, form)` sorted oldest -> newest.

    Deduplicates restated comparative rows by keeping the most recently filed value per period end.
    """
    metric_key = metric.lower()
    if metric_key not in XBRL_METRIC_TAGS:
        raise ValueError(f"Unknown XBRL metric '{metric}'. Supported: {sorted(XBRL_METRIC_TAGS)}")

    data = _load_xbrl_json(data_dir, ticker)
    entity_name = str(data.get("entityName", ticker.upper()))
    us_gaap = data.get("facts", {}).get("us-gaap", {})
    is_instant = metric_key in _INSTANT_METRICS

    # Collect matching entries across canonical tag aliases (preferring the first tag that yields data)
    by_period_end: dict[str, XBRLFact] = {}
    for tag in XBRL_METRIC_TAGS[metric_key]:
        tag_obj = us_gaap.get(tag)
        if not tag_obj:
            continue
        units = tag_obj.get("units", {})
        for unit_name, rows in units.items():
            if metric_key == "diluted_eps" and "USD/shares" not in unit_name:
                continue
            if metric_key == "shares_diluted" and unit_name != "shares":
                continue
            if metric_key not in ("diluted_eps", "shares_diluted") and unit_name != "USD":
                continue

            for row in rows:
                row_form = str(row.get("form", ""))
                if row_form != form:
                    continue
                end_str = str(row.get("end", ""))
                start_str = row.get("start")
                filed_str = str(row.get("filed", ""))
                val = row.get("val")
                if not end_str or val is None:
                    continue

                if not is_instant:
                    d_start = _parse_iso_date(start_str)
                    d_end = _parse_iso_date(end_str)
                    if not d_start or not d_end:
                        continue
                    days = (d_end - d_start).days
                    if form == "10-K" and not (330 <= days <= 390):
                        continue
                    if form == "10-Q" and not (75 <= days <= 105):
                        continue

                fact = XBRLFact(
                    ticker=ticker.upper(),
                    entity_name=entity_name,
                    metric=metric_key,
                    tag=tag,
                    fy=int(row.get("fy") or end_str[:4]),
                    fp=str(row.get("fp", "FY" if form == "10-K" else "")),
                    form=row_form,
                    start=str(start_str) if start_str else None,
                    end=end_str,
                    filed=filed_str,
                    val=float(val),
                    unit=unit_name,
                    accn=str(row.get("accn", "")),
                )
                prev = by_period_end.get(end_str)
                if prev is None or fact.filed >= prev.filed:
                    by_period_end[end_str] = fact

    ordered = sorted(by_period_end.values(), key=lambda f: f.end)
    return ordered[-limit:] if limit > 0 else ordered


def compute_xbrl_yoy_margin_or_growth(
    data_dir: Path,
    ticker: str,
    metric: str = "revenue",
) -> dict[str, Any]:
    """Compute exact latest audited YoY % growth from official SEC XBRL 10-K facts."""
    series = query_xbrl_ground_truth(data_dir, ticker, metric, form="10-K", limit=5)
    if len(series) < 2:
        raise ValueError(f"Need >=2 annual 10-K XBRL facts for {ticker} {metric}, found {len(series)}.")
    prev, curr = series[-2], series[-1]
    yoy_pct = ((curr.val - prev.val) / abs(prev.val)) * 100.0
    return {
        "ticker": ticker.upper(),
        "entity_name": curr.entity_name,
        "metric": metric,
        "prev_end": prev.end,
        "curr_end": curr.end,
        "prev_val": prev.val,
        "curr_val": curr.val,
        "yoy_growth_pct": round(yoy_pct, 2),
        "prev_filed": prev.filed,
        "curr_filed": curr.filed,
    }


def compute_xbrl_gross_margin_delta(data_dir: Path, ticker: str) -> dict[str, Any]:
    """Compute exact latest audited YoY GAAP Gross Margin change (percentage points) via SEC XBRL."""
    revs = {f.end: f for f in query_xbrl_ground_truth(data_dir, ticker, "revenue", form="10-K", limit=6)}
    cogs = {f.end: f for f in query_xbrl_ground_truth(data_dir, ticker, "cost_of_revenue", form="10-K", limit=6)}
    common_ends = sorted(set(revs) & set(cogs))
    if len(common_ends) < 2:
        raise ValueError(f"Need >=2 common annual periods for {ticker} revenue & COGS in XBRL.")
    e_prev, e_curr = common_ends[-2], common_ends[-1]
    gm_prev = ((revs[e_prev].val - cogs[e_prev].val) / revs[e_prev].val) * 100.0
    gm_curr = ((revs[e_curr].val - cogs[e_curr].val) / revs[e_curr].val) * 100.0
    delta_pp = gm_curr - gm_prev
    return {
        "ticker": ticker.upper(),
        "entity_name": revs[e_curr].entity_name,
        "prev_end": e_prev,
        "curr_end": e_curr,
        "prev_revenue": revs[e_prev].val,
        "prev_cogs": cogs[e_prev].val,
        "curr_revenue": revs[e_curr].val,
        "curr_cogs": cogs[e_curr].val,
        "prev_gross_margin_pct": round(gm_prev, 2),
        "curr_gross_margin_pct": round(gm_curr, 2),
        "delta_pp": round(delta_pp, 2),
    }


# ---------------------------------------------------------------------------
# 4. arXiv Metadata & Verbatim Oracle (`build_arxiv_ground_truth`)
# ---------------------------------------------------------------------------

_KNOWN_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("RULER", r"\bRULER\b"),
    ("LongBench", r"\bLongBench(?:-v2)?\b"),
    ("InfiniteBench", r"\bInfiniteBench\b"),
    ("NIAH", r"\b(?:NIAH|Needle[- ]in[- ]a[- ]Haystack)\b"),
    ("PG-19", r"\bPG-?19\b"),
    ("WikiText", r"\bWikiText(?:-?(?:2|103))?\b"),
    ("SCROLLS", r"\bSCROLLS\b"),
    ("BABILong", r"\bBABILong\b"),
    ("GSM8K", r"\bGSM-?8K\b"),
    ("MMLU", r"\bMMLU\b"),
    ("NarrativeQA", r"\bNarrativeQA\b"),
    ("HotpotQA", r"\bHotpotQA\b"),
    ("QuALITY", r"\bQuALITY\b"),
    ("LRA", r"\bLong Range Arena\b"),
)


def _extract_verified_sentence(text: str, keywords: tuple[str, ...]) -> str | None:
    """Find a clean, readable, exact verbatim sentence present inside `text`."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not (55 <= len(line) <= 220):
            continue
        if line.startswith("==="):
            continue
        low = line.lower()
        if any(k in low for k in keywords) and line in text:
            return line
    return None


def build_arxiv_ground_truth(
    data_dir: Path,
    arxiv_ids: list[str] | None = None,
    max_papers: int | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic verified metadata, benchmark mentions, and verbatim quotes from `data/arxiv/`."""
    catalog_path = Path(data_dir) / "arxiv" / "catalog.json"
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"arXiv catalog missing: {catalog_path}. Run `uv run savant-eval fetch arxiv` first."
        )
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    wanted = set(arxiv_ids) if arxiv_ids else None

    rows: list[dict[str, Any]] = []
    for paper in catalog.get("papers", []):
        aid = str(paper.get("arxiv_id", ""))
        if wanted is not None and aid not in wanted:
            continue
        txt_path = Path(paper["txt_path"])
        if not txt_path.exists():
            continue
        text = txt_path.read_text(encoding="utf-8", errors="ignore")
        authors = list(paper.get("authors", []))
        published = str(paper.get("published", ""))

        benchmarks_found = [
            name for name, pat in _KNOWN_BENCHMARKS if re.search(pat, text, flags=re.IGNORECASE)
        ]
        limitation_quote = _extract_verified_sentence(
            text, ("limitation", "future work", "drawback", "bottleneck", "challenge", "however,")
        )
        conclusion_quote = _extract_verified_sentence(
            text, ("we propose", "we introduce", "outperform", "achieves", "demonstrate")
        )

        rows.append(
            {
                "arxiv_id": aid,
                "title": str(paper.get("title", "")),
                "published": published,
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "first_author": authors[0] if authors else "",
                "authors": authors,
                "categories": list(paper.get("categories", [])),
                "token_count": int(paper.get("token_count", 0)),
                "benchmarks_found": benchmarks_found,
                "limitation_quote": limitation_quote,
                "conclusion_quote": conclusion_quote,
                "txt_path": str(txt_path.resolve()),
            }
        )
        if max_papers is not None and len(rows) >= max_papers:
            break
    return rows


def load_verified_arxiv_figures(data_dir: Path) -> list[dict[str, Any]]:
    """Return real extracted arXiv figure PNG entries paired with captions and existing source papers."""
    mp = Path(data_dir) / "arxiv" / "figures" / "figures_manifest.json"
    if not mp.exists():
        raise FileNotFoundError(
            f"arXiv figures manifest missing: {mp}. Run `uv run savant-eval fetch figures` first."
        )
    data = json.loads(mp.read_text(encoding="utf-8"))
    verified: list[dict[str, Any]] = []
    for fig in data.get("figures", []):
        img_p = Path(fig.get("image_path", ""))
        txt_p = Path(fig.get("paper_txt_path", ""))
        if img_p.exists() and txt_p.exists():
            verified.append(fig)
    return verified
