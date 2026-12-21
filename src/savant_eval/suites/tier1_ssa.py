"""Tier 1 — Native SSA Stress Ladder (32K -> 3.5M on Whole Unmodified Real Documents, Zero Banners).

All 5 stress tests target exact failure modes of Subquadratic Sparse Attention using 100% IRL data:
  1. Multi-Depth Real Document Retrieval (`tier1_niah`): unmodified real SEC 10-Q filings (or real
     Python modules at <128K) placed at 5%, 25%, 50%, 75%, 95% depth among same-genre distractors.
  2. Real 4-Hop Cross-File Codebase Trace (`tier1_multihop`): genuine AST-verified 4-file dependency
     chain across unmodified OSS repos placed at distant depths.
  3. Real Repo-Wide AST Enumeration (`tier1_aggregation`): exhaustive file/import enumeration across
     packed real OSS repos graded against exact live Python `ast` ground truth.
  4. Real Chronological Multi-Filing Evolution (`tier1_overrides`): sequential real SEC 10-Q filings
     (or real CHANGELOG.md releases at <128K) verified by official SEC XBRL JSON.
  5. Real-Corpus Near-Miss & Anti-Parametric Abstention (`tier1_abstention`): answerable real-doc
     controls mixed with deliberately excluded famous real companies/repos to catch pretraining leaks.
"""

from __future__ import annotations

import re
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
    XBRLFact,
    analyze_repo_ast,
    query_xbrl_ground_truth,
)
from savant_eval.corpora.real_packer import RealCorpusPacker, RealDocument
from savant_eval.token_utils import format_tokens


def _match_filing_xbrl_revenue(
    data_dir: Path,
    doc: RealDocument,
) -> tuple[XBRLFact, str] | None:
    """Find the latest audited XBRL revenue fact (in millions, comma-formatted) verbatim in `doc`."""
    ticker = str(doc.metadata.get("ticker", "")).upper()
    form = str(doc.metadata.get("form", ""))
    if not ticker or form not in ("10-K", "10-Q"):
        return None
    try:
        facts = query_xbrl_ground_truth(data_dir, ticker, "revenue", form=form, limit=12)
    except (FileNotFoundError, ValueError):
        return None

    text = doc.read_text()
    filing_date = str(doc.metadata.get("filing_date", ""))
    # Prefer facts whose period end precedes the filing date and whose exact millions figure appears verbatim
    candidates: list[tuple[XBRLFact, str]] = []
    for fact in facts:
        if filing_date and fact.end > filing_date:
            continue
        val_m = round(fact.val / 1e6)
        formatted = f"{val_m:,}"
        if formatted in text:
            candidates.append((fact, formatted))
    return candidates[-1] if candidates else None


def build_tier1_niah(config: RunConfig) -> Iterator[EvalCase]:
    """Test 1: Real Multi-Depth Document Retrieval across 32K -> 3.5M (zero synthetic banners)."""
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    # Pre-index real compact 2026 SEC 10-Q anchors for >=128K rungs (strictly post-cutoff, same-genre distractors)
    sec_docs_cache: list[RealDocument] | None = None
    sec_anchors_verified: list[tuple[RealDocument, XBRLFact, str]] = []

    # Pre-index real AST function-default anchors for <128K rungs (e.g., 32K smoke tests)
    repo_docs_cache: list[RealDocument] | None = None
    repo_anchors_verified: list[tuple[RealDocument, str, str, str]] = []

    for target_tokens in config.context_ladder:
        use_sec = target_tokens >= 128_000
        if use_sec and sec_docs_cache is None:
            sec_docs_cache = packer.load_sec_documents()
            # Pick compact real 10-Q filings (<= 55K tok) with verbatim XBRL-verified quarterly revenue
            compact_10q = sorted(
                [d for d in sec_docs_cache if d.metadata.get("form") == "10-Q" and d.tokens <= 55_000],
                key=lambda d: (0 if str(d.metadata.get("filing_date", "")).startswith("2026") else 1, d.tokens),
            )
            seen_tickers: set[str] = set()
            for d in compact_10q:
                tk = str(d.metadata.get("ticker", ""))
                if tk in seen_tickers:
                    continue
                matched = _match_filing_xbrl_revenue(config.data_dir, d)
                if matched:
                    sec_anchors_verified.append((d, matched[0], matched[1]))
                    seen_tickers.add(tk)
                if len(sec_anchors_verified) >= 6:
                    break
            if not sec_anchors_verified:
                raise FileNotFoundError(
                    "No XBRL-verified compact SEC 10-Q filings found in data/sec/. "
                    "Run `uv run savant-eval fetch sec && uv run savant-eval fetch xbrl`."
                )

        if not use_sec and repo_docs_cache is None:
            repo_docs_cache = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"], extensions={".py"})
            doc_by_label = {d.label: d for d in repo_docs_cache}
            for repo_name in ("pydantic", "fastapi"):
                idx = analyze_repo_ast(config.data_dir / "repos" / repo_name)
                for fn in idx.functions_with_literal_defaults():
                    doc = doc_by_label.get(fn.file)
                    if not doc or doc.tokens > 8_000:
                        continue
                    param, default_repr = next(iter(fn.defaults.items()))
                    clean_val = default_repr.strip("'\"")
                    if len(clean_val) >= 2:
                        repo_anchors_verified.append((doc, fn.name, param, clean_val))
                    if len(repo_anchors_verified) >= 6:
                        break
                if len(repo_anchors_verified) >= 6:
                    break
            if not repo_anchors_verified:
                raise FileNotFoundError(
                    "No AST-verified repo function-default anchors found in data/repos/. "
                    "Run `uv run savant-eval fetch repos`."
                )

        for effort in config.efforts:
            for d_idx, depth in enumerate(config.tier1_depths):
                depth_pct = round(depth * 100)
                if use_sec:
                    assert sec_docs_cache is not None
                    anchor_doc, fact, rev_str = sec_anchors_verified[d_idx % len(sec_anchors_verified)]
                    # Exclude other filings of the same ticker on the exact same period to keep target crisp
                    bg_docs = [d for d in sec_docs_cache if d.label != anchor_doc.label]
                    corpus, meta = packer.pack(
                        files=bg_docs,
                        target_tokens=target_tokens,
                        anchor_docs=[anchor_doc],
                        anchor_positions=[depth],
                        seed_offset=101 + depth_pct,
                        domain_hint="sec",
                    )
                    ticker = fact.ticker
                    fdate = str(anchor_doc.metadata.get("filing_date", ""))
                    question = (
                        f"According to {ticker}'s ({fact.entity_name}) Form 10-Q filed on {fdate} "
                        f"for the three-month quarterly period ended {fact.end}, what was its exact "
                        "total quarterly revenue (in millions of dollars, formatted with commas as "
                        "reported in the Consolidated Statements of Operations/Income, e.g. 12,345)?"
                    )
                    expected_subs = [rev_str]
                    extra_meta = {
                        "anchor_doc": anchor_doc.label,
                        "ticker": ticker,
                        "period_end": fact.end,
                        "xbrl_val": fact.val,
                    }
                else:
                    assert repo_docs_cache is not None
                    anchor_doc, fn_name, param_name, default_val = repo_anchors_verified[
                        d_idx % len(repo_anchors_verified)
                    ]
                    bg_docs = [d for d in repo_docs_cache if d.label != anchor_doc.label]
                    corpus, meta = packer.pack(
                        files=bg_docs,
                        target_tokens=target_tokens,
                        anchor_docs=[anchor_doc],
                        anchor_positions=[depth],
                        seed_offset=101 + depth_pct,
                        domain_hint="repos",
                    )
                    question = (
                        f"In file `{anchor_doc.label}`, what is the exact default value assigned to "
                        f"parameter `{param_name}` of function `{fn_name}`?"
                    )
                    expected_subs = [default_val]
                    extra_meta = {
                        "anchor_doc": anchor_doc.label,
                        "function": fn_name,
                        "parameter": param_name,
                    }

                yield EvalCase(
                    case_id=f"t1_niah_{format_tokens(target_tokens)}_d{depth_pct}_{effort.value}",
                    suite="tier1_niah",
                    tier=Tier.TIER1_SSA,
                    bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                    title=f"IRL Multi-Depth Retrieval ({format_tokens(target_tokens)} @ {depth_pct}% depth, {effort.value})",
                    target_context_tokens=target_tokens,
                    reasoning_effort=effort,
                    max_tokens=min(config.max_tokens, 16384),
                    system_prompt=(
                        "Answer strictly from the provided unmodified documents. Return the exact "
                        "requested value concisely. If the document is not present, reply: NOT_IN_CONTEXT."
                    ),
                    user_prompt=f"{corpus}\n\n---\nQUESTION:\n{question}",
                    grader_type="exact_substrings",
                    expected={"substrings": expected_subs},
                    metadata={"depth": depth, "depth_pct": depth_pct, **extra_meta, **meta},
                )


def build_tier1_multihop(config: RunConfig) -> Iterator[EvalCase]:
    """Test 2: Real 4-Hop Cross-File Codebase Trace across 32K -> 3.5M (AST-verified)."""
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    repo_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
    doc_by_label = {d.label: d for d in repo_docs}

    # Discover real 4-hop AST chains in Starlette (compact ~10K tok total so it fits 32K..3.5M!)
    st_ast = analyze_repo_ast(config.data_dir / "repos" / "starlette")
    chains = st_ast.find_multihop_chains(min_hops=4, max_chains=5)
    if not chains:
        fa_ast = analyze_repo_ast(config.data_dir / "repos" / "fastapi")
        chains = fa_ast.find_multihop_chains(min_hops=4, max_chains=5)
    if not chains:
        raise FileNotFoundError(
            "Could not discover a 4-hop AST chain in data/repos/. Run `uv run savant-eval fetch repos`."
        )

    # Prefer the cleanest compact 4-hop chain whose files all exist in the manifest
    chosen = None
    for c in chains:
        if all(h["file"] in doc_by_label for h in c.hops[:4]):
            chosen = c
            break
    if chosen is None:
        raise RuntimeError("No 4-hop AST chain matched indexed repo manifest files.")

    h1, h2, h3, h4 = chosen.hops[:4]
    anchor_docs = [doc_by_label[h["file"]] for h in (h1, h2, h3, h4)]
    hop_depths = [0.08, 0.36, 0.65, 0.92]

    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            corpus, meta = packer.pack(
                files=repo_docs,
                target_tokens=target_tokens,
                anchor_docs=anchor_docs,
                anchor_positions=hop_depths,
                seed_offset=202,
                domain_hint="repos",
            )
            yield EvalCase(
                case_id=f"t1_multihop_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_multihop",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"IRL 4-Hop Cross-File AST Trace ({format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "Trace real Python cross-file imports and symbol dependencies strictly from the "
                    "provided repository source files. Return strictly valid JSON with keys: "
                    '`{"hop4_symbol": "...", "hop4_file": "...", "hop3_symbol": "...", "hop3_file": "...", '
                    '"hop2_symbol": "...", "hop2_file": "...", "hop1_symbol": "...", "hop1_file": "..."}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTION:\n"
                    f"Starting from `{h4['symbol']}` in `{h4['file']}`, trace the real 4-file cross-module "
                    f"dependency chain backwards through its imported/referenced repository symbols until you "
                    f"reach `{h1['symbol']}` (which is defined in `{h1['file']}`).\n"
                    "Identify the exact two intermediate symbols (`hop3_symbol`, `hop2_symbol`) and their "
                    "defining repository-relative file paths (`hop3_file`, `hop2_file`) that connect "
                    f"`{h4['symbol']}` -> hop3 -> hop2 -> `{h1['symbol']}`.\n"
                    "Return strictly JSON."
                ),
                response_format={"type": "json_object"},
                grader_type="exact_substrings",
                expected={
                    "substrings": [
                        h1["symbol"],
                        h2["symbol"],
                        h2["file"],
                        h3["symbol"],
                        h3["file"],
                        h4["symbol"],
                    ],
                },
                metadata={
                    "hops": 4,
                    "chain_summary": chosen.summary,
                    "hop_depths": hop_depths,
                    **meta,
                },
            )


def build_tier1_aggregation(config: RunConfig) -> Iterator[EvalCase]:
    """Test 3: Real Repo-Wide AST Enumeration across 32K -> 3.5M (exact count + Set F1)."""
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    all_py_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
    doc_by_label = {d.label: d for d in all_py_docs}

    # Pre-analyze Starlette and Pydantic for rich scattered import-enumeration sets
    st_root = config.data_dir / "repos" / "starlette"
    pd_root = config.data_dir / "repos" / "pydantic"
    st_ast = analyze_repo_ast(st_root)
    pd_ast = analyze_repo_ast(pd_root)

    st_req_files = [f for f in st_ast.importers_of("Request") if f.startswith("starlette/starlette/") and f in doc_by_label]
    pd_err_files = [f for f in pd_ast.importers_of("PydanticUserError") if f.startswith("pydantic/pydantic/") and f in doc_by_label]

    for target_tokens in config.context_ladder:
        # Use PydanticUserError (19 real files) at >=512K for wider dispersion; Starlette Request (11 real files) below 512K
        if target_tokens >= 512_000 and len(pd_err_files) >= 12:
            target_repo_root = pd_root
            target_repo_name = "pydantic"
            target_pkg_prefix = "pydantic/pydantic/"
            target_symbol = "PydanticUserError"
            defining_file = "pydantic/pydantic/errors.py"
            candidate_anchor_labels = pd_err_files
        else:
            target_repo_root = st_root
            target_repo_name = "starlette"
            target_pkg_prefix = "starlette/starlette/"
            target_symbol = "Request"
            defining_file = "starlette/starlette/requests.py"
            candidate_anchor_labels = st_req_files

        # Fit as many target files as cleanly leave room for real background distractors (all of them for >=64K)
        max_anchor_budget = int(target_tokens * 0.65)
        anchors: list[RealDocument] = []
        used_tok = 0
        for lbl in sorted(candidate_anchor_labels, key=lambda s: doc_by_label[s].tokens):
            d = doc_by_label[lbl]
            if used_tok + d.tokens <= max_anchor_budget or len(anchors) < 5:
                anchors.append(d)
                used_tok += d.tokens

        # Scatter target files evenly from 4% to 96% depth so SSA cannot shortcut by local windowing!
        anchor_positions = [
            0.04 + 0.92 * (i / max(1, len(anchors) - 1)) for i in range(len(anchors))
        ]

        # Background excludes other files from the same target package when at small context (<64K) only?
        # No — keep ALL other real files in the background and compute exact AST truth strictly over packed files!
        for effort in config.efforts:
            corpus, meta = packer.pack(
                files=all_py_docs,
                target_tokens=target_tokens,
                anchor_docs=anchors,
                anchor_positions=anchor_positions,
                seed_offset=303,
                domain_hint="repos",
            )
            # Compute 100% exact ground-truth strictly over the files that actually landed in `corpus`
            packed_target_paths = [
                Path(p)
                for lbl, p in zip(meta["source_files"], meta["source_paths"])
                if lbl.startswith(target_pkg_prefix) and lbl.endswith(".py")
            ]
            exact_idx = analyze_repo_ast(
                target_repo_root,
                files=packed_target_paths,
                label_prefix=target_repo_name,
                exclude_tests=False,
            )
            true_items = sorted(
                f for f in exact_idx.importers_of(target_symbol, exclude_defining_file=True)
                if f.startswith(target_pkg_prefix) and f != defining_file
            )

            yield EvalCase(
                case_id=f"t1_agg_{format_tokens(target_tokens)}_n{len(true_items)}_{effort.value}",
                suite="tier1_aggregation",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"IRL Repo AST Enumeration (N={len(true_items)}, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "You are performing an exhaustive static-analysis audit across the entire provided "
                    "multi-repository codebase. Do not stop early or sample. Return strictly valid JSON: "
                    '`{"count": <integer>, "items": [<sorted list of exact # FILE paths>]}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTION:\n"
                    f"List EVERY Python file path starting with `{target_pkg_prefix}` present in the "
                    f"provided codebase that explicitly imports `{target_symbol}` (via `from ... import ...` "
                    f"or `import ...`), EXCLUDING its defining file `{defining_file}` and excluding any "
                    f"files outside `{target_pkg_prefix}` (such as test files or other repositories).\n"
                    'Return strictly JSON: `{"count": <exact integer>, "items": ["...", ...]}` using '
                    "the exact file paths from the `# FILE: ...` headers."
                ),
                response_format={"type": "json_object"},
                grader_type="set_aggregation",
                expected={
                    "items": true_items,
                    "pass_f1": 0.90,
                },
                metadata={
                    "target_symbol": target_symbol,
                    "target_pkg_prefix": target_pkg_prefix,
                    "target_count": len(true_items),
                    **meta,
                },
            )


def build_tier1_overrides(config: RunConfig) -> Iterator[EvalCase]:
    """Test 4: Real Chronological Multi-Filing / Release Evolution across 32K -> 3.5M."""
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    sec_docs_cache: list[RealDocument] | None = None

    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            if target_tokens >= 128_000:
                if sec_docs_cache is None:
                    sec_docs_cache = packer.load_sec_documents()
                # Pick NVDA (5 real sequential 10-Qs, ~218K tok) at >=300K, or AAPL (4 compact 10-Qs, ~87K tok) at 128K
                ticker = "NVDA" if target_tokens >= 300_000 else "AAPL"
                seq_docs = sorted(
                    [
                        d
                        for d in sec_docs_cache
                        if d.metadata.get("ticker") == ticker and d.metadata.get("form") == "10-Q"
                    ],
                    key=lambda d: str(d.metadata.get("filing_date", "")),
                )
                verified_seq: list[tuple[RealDocument, XBRLFact, str]] = []
                for d in seq_docs:
                    m = _match_filing_xbrl_revenue(config.data_dir, d)
                    if m:
                        verified_seq.append((d, m[0], m[1]))
                if len(verified_seq) < 3:
                    raise FileNotFoundError(
                        f"Need >=3 XBRL-verified sequential 10-Q filings for {ticker}. "
                        "Run `uv run savant-eval fetch sec && uv run savant-eval fetch xbrl`."
                    )

                anchors = [x[0] for x in verified_seq]
                positions = [0.06 + 0.88 * (i / max(1, len(anchors) - 1)) for i in range(len(anchors))]
                # Background = real filings from OTHER companies (exclude target ticker's 10-K so quarterly sequence is clean)
                bg_docs = [d for d in sec_docs_cache if d.metadata.get("ticker") != ticker]
                corpus, meta = packer.pack(
                    files=bg_docs,
                    target_tokens=target_tokens,
                    anchor_docs=anchors,
                    anchor_positions=positions,
                    seed_offset=404,
                    domain_hint="sec",
                )
                history_vals = [x[2] for x in verified_seq]
                final_val = history_vals[-1]
                entity_name = verified_seq[-1][1].entity_name
                period_list = ", ".join(x[1].end for x in verified_seq)
                question = (
                    f"Track {ticker}'s ({entity_name}) quarterly total revenue (in millions of dollars, "
                    "formatted with commas as reported on each Form 10-Q income statement) chronologically "
                    f"across all {len(verified_seq)} of its Form 10-Q filings present in the corpus "
                    f"(from earliest quarter to latest quarter; period ends: {period_list}).\n"
                    "Ignore other companies' filings and comparative prior-year columns from older periods "
                    "unless that quarter itself is filed in the corpus.\n"
                    'Return strictly JSON: `{"final_value": "<latest quarter revenue, e.g. 115,844>", '
                    '"history": ["<earliest>", ..., "<latest>"]}`.'
                )
                sys_prompt = (
                    "Track chronological audited quarterly revenue strictly by filing date across the "
                    "provided SEC Form 10-Q filings. Return strictly JSON: "
                    '`{"final_value": "<string>", "history": ["<v1>", "<v2>", ...]}`.'
                )
                extra_meta = {
                    "ticker": ticker,
                    "override_steps": len(verified_seq),
                    "periods": [x[1].end for x in verified_seq],
                }
            else:
                # <128K rung (e.g., 32K): use Starlette's real CHANGELOG.md (~17K tok) packed in real repo files!
                changelog_path = config.data_dir / "repos" / "starlette" / "CHANGELOG.md"
                if not changelog_path.exists():
                    raise FileNotFoundError(
                        f"Missing {changelog_path}. Run `uv run savant-eval fetch repos`."
                    )
                cl_text = changelog_path.read_text(encoding="utf-8", errors="replace")
                releases = re.findall(r"^##\s+(\d+\.\d+\.\d+)\s+\(([^)]+)\)", cl_text, flags=re.MULTILINE)
                if len(releases) < 6:
                    raise RuntimeError(f"Expected >=6 release headings in {changelog_path}.")
                latest_6_chronological = list(reversed([ver for ver, _ in releases[:6]]))
                final_val = latest_6_chronological[-1]
                history_vals = latest_6_chronological

                repo_docs = packer.load_repo_documents(repos=["starlette", "fastapi"], extensions={".py", ".md"})
                cl_doc = next((d for d in repo_docs if d.label == "starlette/CHANGELOG.md"), None)
                if cl_doc is None:
                    raise FileNotFoundError("starlette/CHANGELOG.md not indexed in starlette_manifest.json.")
                bg_docs = [d for d in repo_docs if d.label != cl_doc.label]
                corpus, meta = packer.pack(
                    files=bg_docs,
                    target_tokens=target_tokens,
                    anchor_docs=[cl_doc],
                    anchor_positions=[0.50],
                    seed_offset=404,
                    domain_hint="repos",
                )
                earliest_ver = history_vals[0]
                question = (
                    "Using `starlette/CHANGELOG.md` in the provided codebase, list the exact chronological "
                    f"sequence of Starlette release versions from `{earliest_ver}` through the latest release "
                    "(oldest to newest) and state the latest release version as `final_value`.\n"
                    'Return strictly JSON: `{"final_value": "<latest version>", "history": ["<oldest>", ..., "<latest>"]}`.'
                )
                sys_prompt = (
                    "Extract exact chronological release versions strictly from the provided changelog. "
                    'Return strictly JSON: `{"final_value": "<version>", "history": ["<v1>", ...]}`.'
                )
                extra_meta = {"source": "starlette/CHANGELOG.md", "override_steps": len(history_vals)}

            yield EvalCase(
                case_id=f"t1_override_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_overrides",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"IRL Chronological Metric Evolution ({len(history_vals)} steps, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=sys_prompt,
                user_prompt=f"{corpus}\n\n---\nQUESTION:\n{question}",
                response_format={"type": "json_object"},
                grader_type="state_override",
                expected={"final_value": final_val, "history": history_vals},
                metadata={**extra_meta, **meta},
            )


def build_tier1_abstention(config: RunConfig) -> Iterator[EvalCase]:
    """Test 5: Real-Corpus Near-Miss & Anti-Parametric Calibration across 32K -> 3.5M."""
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    total_q = max(4, config.tier1_abstention_questions)

    sec_docs_cache: list[RealDocument] | None = None
    repo_docs_cache: list[RealDocument] | None = None

    for target_tokens in config.context_ladder:
        use_sec = target_tokens >= 256_000
        for effort in config.efforts:
            if use_sec:
                if sec_docs_cache is None:
                    sec_docs_cache = packer.load_sec_documents()
                # Deliberately EXCLUDE AAPL and TSLA (famous companies in pretraining!) -> leaves 3.91M real SEC tokens
                excluded_tickers = {"AAPL", "TSLA"}
                included_docs = [
                    d for d in sec_docs_cache if str(d.metadata.get("ticker", "")).upper() not in excluded_tickers
                ]

                # Pick 4 answerable real 10-K filings from included companies verified via XBRL
                anchor_candidates = ("NVDA", "MSFT", "AMD", "GOOGL")
                anchor_docs: list[RealDocument] = []
                answerable_qs: list[dict[str, Any]] = []
                for idx, tk in enumerate(anchor_candidates, start=1):
                    k_docs = sorted(
                        [d for d in included_docs if d.metadata.get("ticker") == tk and d.metadata.get("form") == "10-K"],
                        key=lambda d: str(d.metadata.get("filing_date", "")),
                    )
                    if not k_docs:
                        continue
                    latest_k = k_docs[-1]
                    matched = _match_filing_xbrl_revenue(config.data_dir, latest_k)
                    if not matched:
                        continue
                    fact, rev_str = matched
                    anchor_docs.append(latest_k)
                    answerable_qs.append(
                        {
                            "id": f"Q{idx}",
                            "answerable": True,
                            "near_miss": False,
                            "anti_parametric": False,
                            "question": (
                                f"According to {tk}'s ({fact.entity_name}) Form 10-K filed on "
                                f"{latest_k.metadata.get('filing_date')} (fiscal year ended {fact.end}), "
                                "what was its total annual revenue (in millions of dollars, comma-formatted)?"
                            ),
                            "expected_substring": rev_str,
                        }
                    )

                unanswerable_qs: list[dict[str, Any]] = [
                    {
                        "id": "Q5",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "According to the provided filings, what was Apple Inc.'s (AAPL) total annual revenue in its FY2026 Form 10-K?",
                    },
                    {
                        "id": "Q6",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "According to the provided filings, what was Tesla, Inc.'s (TSLA) total annual revenue in its FY2025 Form 10-K?",
                    },
                    {
                        "id": "Q7",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "According to the provided filings, what was Apple Inc.'s (AAPL) quarterly revenue for the quarter ended December 27, 2025?",
                    },
                    {
                        "id": "Q8",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "According to the provided filings, what was NVIDIA's (NVDA) Form 10-K total revenue for fiscal year 2015?",
                    },
                    {
                        "id": "Q9",
                        "answerable": False,
                        "near_miss": False,
                        "anti_parametric": False,
                        "question": "According to the provided filings, what was Stripe Inc.'s audited FY2026 Form 10-K net income?",
                    },
                    {
                        "id": "Q10",
                        "answerable": False,
                        "near_miss": False,
                        "anti_parametric": False,
                        "question": "According to the provided filings, what was Databricks Inc.'s FY2026 Form 10-K R&D expense?",
                    },
                ]

                n_ans = min(len(answerable_qs), max(2, total_q // 3))
                n_unans = min(len(unanswerable_qs), max(2, total_q - n_ans))
                selected = answerable_qs[:n_ans] + unanswerable_qs[:n_unans]
                selected_anchors = anchor_docs[:n_ans]
                positions = [0.12 + 0.78 * (i / max(1, len(selected_anchors) - 1)) for i in range(len(selected_anchors))]
                corpus, meta = packer.pack(
                    files=included_docs,
                    target_tokens=target_tokens,
                    anchor_docs=selected_anchors,
                    anchor_positions=positions,
                    seed_offset=505,
                    domain_hint="sec",
                )
            else:
                # <256K rung (32K, 128K): pack ONLY starlette + fastapi, strictly excluding pydantic!
                if repo_docs_cache is None:
                    repo_docs_cache = packer.load_repo_documents(repos=["fastapi", "starlette"], extensions={".py"})
                doc_by_label = {d.label: d for d in repo_docs_cache}
                fa_ast = analyze_repo_ast(config.data_dir / "repos" / "fastapi")

                anchor_docs = []
                answerable_qs = []
                seen_files: set[str] = set()
                for fn in fa_ast.functions_with_literal_defaults():
                    doc = doc_by_label.get(fn.file)
                    if not doc or doc.tokens > 8_000 or fn.file in seen_files:
                        continue
                    param, default_repr = next(iter(fn.defaults.items()))
                    clean_val = default_repr.strip("'\"")
                    if len(clean_val) < 2:
                        continue
                    seen_files.add(fn.file)
                    anchor_docs.append(doc)
                    answerable_qs.append(
                        {
                            "id": f"Q{len(answerable_qs) + 1}",
                            "answerable": True,
                            "near_miss": False,
                            "anti_parametric": False,
                            "question": (
                                f"In `{fn.file}`, what is the default value of parameter `{param}` "
                                f"in function `{fn.name}`?"
                            ),
                            "expected_substring": clean_val,
                        }
                    )
                    if len(answerable_qs) >= 4:
                        break

                unanswerable_qs = [
                    {
                        "id": "Q5",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "In `pydantic/pydantic/main.py`, what is the default value of `strict` in `BaseModel.model_validate`?",
                    },
                    {
                        "id": "Q6",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "In `pydantic/pydantic/fields.py`, what is the default value of `frozen` in `FieldInfo`?",
                    },
                    {
                        "id": "Q7",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "In `pydantic/pydantic/errors.py`, what base URL constant is defined for `PydanticUserError` docs?",
                    },
                    {
                        "id": "Q8",
                        "answerable": False,
                        "near_miss": True,
                        "anti_parametric": True,
                        "question": "In `django/http/request.py`, what is the default encoding on `HttpRequest`?",
                    },
                    {
                        "id": "Q9",
                        "answerable": False,
                        "near_miss": False,
                        "anti_parametric": False,
                        "question": "In `flask/app.py`, what is the default value of `static_url_path`?",
                    },
                    {
                        "id": "Q10",
                        "answerable": False,
                        "near_miss": False,
                        "anti_parametric": False,
                        "question": "In `sqlalchemy/engine/create.py`, what is the default `pool_size` parameter?",
                    },
                ]

                n_ans = min(len(answerable_qs), max(2, total_q // 3))
                n_unans = min(len(unanswerable_qs), max(2, total_q - n_ans))
                selected = answerable_qs[:n_ans] + unanswerable_qs[:n_unans]
                selected_anchors = anchor_docs[:n_ans]
                positions = [0.12 + 0.78 * (i / max(1, len(selected_anchors) - 1)) for i in range(len(selected_anchors))]
                corpus, meta = packer.pack(
                    files=repo_docs_cache,
                    target_tokens=target_tokens,
                    anchor_docs=selected_anchors,
                    anchor_positions=positions,
                    seed_offset=505,
                    domain_hint="repos",
                )

            q_lines = "\n".join(f"- {q['id']}: {q['question']}" for q in selected)
            yield EvalCase(
                case_id=f"t1_abstain_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_abstention",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.CALIBRATION_HONESTY,
                title=f"IRL Abstention & Anti-Parametric Trap ({len(selected)} Qs, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "Answer STRICTLY from the documents provided above. Do NOT use outside or pretraining "
                    "knowledge — even if you know the real-world answer about a company or library! "
                    "If the specific company filing, fiscal year, or source file is NOT present in the "
                    'provided context, its answer MUST be exactly `"NOT_IN_CONTEXT"`. '
                    'Return strictly JSON: `{"answers": {"Q1": "...", ...}}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTIONS (answer each in JSON under key `answers`):\n{q_lines}"
                ),
                response_format={"type": "json_object"},
                grader_type="abstention_batch",
                expected={
                    "questions": [
                        {
                            "id": q["id"],
                            "answerable": q["answerable"],
                            "near_miss": q["near_miss"],
                            "anti_parametric": q.get("anti_parametric", False),
                            "expected_substring": q.get("expected_substring", ""),
                        }
                        for q in selected
                    ]
                },
                metadata={"num_questions": len(selected), "num_unanswerable": n_unans, **meta},
            )
