"""Tier 3 — Systems, Prompt Caching ROI, Reasoning Effort Sweep, and 4M Ceiling Probes (100% IRL).

Validates SubQ Savant 1.4 operational claims on pure unmodified real-world corpora:
  - `tier3_cache` (2.0M Cold -> Warm): identical 2.0M-token prefix of real unchopped 12-company
    SEC filings (or real repos on small smoke budgets) + shared `prompt_cache_key`, asking two
    distinct XBRL/AST-verified questions back-to-back.
  - `tier3_effort_sweep` (1.0M low/high/max): genuinely hard 3-company audited SEC 10-K R&D
    intensity reconciliation (NVDA, AMD, MSFT buried at 14%, 50%, 86% depth) so `low` vs `high`
    vs `max` reasoning effort exhibits meaningful accuracy/latency/cost differentiation.
  - `tier3_ceiling` (3.5M & 3.9M): pure unmodified `FastAPI + Pydantic + Starlette` repositories
    with a real 4-hop AST cross-file dependency trace spanning 4%..96% of the 3.9M-token window.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from savant_eval.config import (
    EvalCase,
    ReasoningEffort,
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


def _latest_10k_with_xbrl(
    data_dir: Path,
    sec_docs: list[RealDocument],
    ticker: str,
    metric: str = "revenue",
) -> tuple[RealDocument, XBRLFact, str]:
    """Return `(latest_10k_doc, xbrl_fact, verbatim_millions_str)` verified in the filing text."""
    k_docs = sorted(
        [d for d in sec_docs if d.metadata.get("ticker") == ticker and d.metadata.get("form") == "10-K"],
        key=lambda d: str(d.metadata.get("filing_date", "")),
    )
    if not k_docs:
        raise FileNotFoundError(
            f"No 10-K filing found for {ticker} in data/sec/. Run `uv run savant-eval fetch sec`."
        )
    doc = k_docs[-1]
    facts = query_xbrl_ground_truth(data_dir, ticker, metric, form="10-K", limit=6)
    text = doc.read_text()
    filing_date = str(doc.metadata.get("filing_date", ""))
    for fact in reversed(facts):
        if filing_date and fact.end > filing_date:
            continue
        formatted = f"{round(fact.val / 1e6):,}"
        if formatted in text:
            return doc, fact, formatted
    raise ValueError(f"Could not match XBRL {metric} verbatim inside {doc.label}.")


def build_tier3_cache(config: RunConfig) -> Iterator[EvalCase]:
    """Send 2 back-to-back IRL queries over the exact same real-corpus prefix + prompt_cache_key."""
    target_tokens = config.tier3_cache_tokens
    effort = config.efforts[0]
    cache_key = f"savant-eval-irl-cache-{config.seed}-{target_tokens}"
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    safe_max_tokens = max(16384, min(config.max_tokens, 32768))

    if target_tokens >= 256_000:
        sec_docs = packer.load_sec_documents()
        nvda_doc, nvda_fact, nvda_rev = _latest_10k_with_xbrl(config.data_dir, sec_docs, "NVDA", "revenue")
        msft_doc, msft_fact, msft_rev = _latest_10k_with_xbrl(config.data_dir, sec_docs, "MSFT", "revenue")

        shared_corpus, meta = packer.pack(
            files=sec_docs,
            target_tokens=target_tokens,
            anchor_docs=[nvda_doc, msft_doc],
            anchor_positions=[0.22, 0.78],
            seed_offset=3101,
            domain_hint="sec",
        )
        system_msg = (
            "Answer strictly from the provided unmodified SEC filings. Return the exact audited "
            "dollar amount in millions (comma-formatted as reported on the income statement). "
            "If not present, reply: NOT_IN_CONTEXT."
        )
        q_cold = (
            f"According to {nvda_doc.label} ({nvda_fact.entity_name}, fiscal year ended {nvda_fact.end}), "
            "what was NVIDIA's exact total annual revenue in millions of dollars (comma-formatted)?"
        )
        q_warm = (
            f"According to {msft_doc.label} ({msft_fact.entity_name}, fiscal year ended {msft_fact.end}), "
            "what was Microsoft's exact total annual revenue in millions of dollars (comma-formatted)?"
        )
        ans_cold, ans_warm = nvda_rev, msft_rev
    else:
        # Small smoke/mock budget (<256K): use real repo files with 2 AST-verified function defaults
        repo_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
        doc_by_label = {d.label: d for d in repo_docs}
        fa_ast = analyze_repo_ast(config.data_dir / "repos" / "fastapi")
        anchors_info: list[tuple[RealDocument, str, str, str]] = []
        seen_f: set[str] = set()
        for fn in fa_ast.functions_with_literal_defaults():
            d = doc_by_label.get(fn.file)
            if not d or d.tokens > 8_000 or fn.file in seen_f:
                continue
            param, default_repr = next(iter(fn.defaults.items()))
            clean_val = default_repr.strip("'\"")
            if len(clean_val) >= 2:
                anchors_info.append((d, fn.name, param, clean_val))
                seen_f.add(fn.file)
            if len(anchors_info) == 2:
                break
        if len(anchors_info) < 2:
            raise FileNotFoundError("Need >=2 AST repo anchors in data/repos/. Run `uv run savant-eval fetch repos`.")
        (d1, fn1, p1, v1), (d2, fn2, p2, v2) = anchors_info
        shared_corpus, meta = packer.pack(
            files=repo_docs,
            target_tokens=target_tokens,
            anchor_docs=[d1, d2],
            anchor_positions=[0.22, 0.78],
            seed_offset=3101,
            domain_hint="repos",
        )
        system_msg = (
            "Answer strictly from the provided unmodified repository source files. Return the exact "
            "default parameter value concisely. If not present, reply: NOT_IN_CONTEXT."
        )
        q_cold = f"In `{d1.label}`, what is the default value of parameter `{p1}` in function `{fn1}`?"
        q_warm = f"In `{d2.label}`, what is the default value of parameter `{p2}` in function `{fn2}`?"
        ans_cold, ans_warm = v1, v2

    # 1) Cold call (populates SubQ prompt cache for `cache_key`)
    yield EvalCase(
        case_id=f"t3_cache_cold_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier3_cache",
        tier=Tier.TIER3_SYSTEMS,
        bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
        title=f"IRL Prompt Cache COLD ({format_tokens(target_tokens)}, {effort.value})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=safe_max_tokens,
        prompt_cache_key=cache_key,
        cache_phase="cold",
        system_prompt=system_msg,
        user_prompt=f"{shared_corpus}\n\n---\nQUESTION:\n{q_cold}",
        grader_type="exact_substrings",
        expected={"substrings": [ans_cold]},
        metadata={"cache_pair": cache_key, **meta},
    )

    # 2) Warm call (exact same shared prefix + same prompt_cache_key + same effort, different trailing question!)
    yield EvalCase(
        case_id=f"t3_cache_warm_{format_tokens(target_tokens)}_{effort.value}",
        suite="tier3_cache",
        tier=Tier.TIER3_SYSTEMS,
        bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
        title=f"IRL Prompt Cache WARM ({format_tokens(target_tokens)}, {effort.value})",
        target_context_tokens=target_tokens,
        reasoning_effort=effort,
        max_tokens=safe_max_tokens,
        prompt_cache_key=cache_key,
        cache_phase="warm",
        system_prompt=system_msg,
        user_prompt=f"{shared_corpus}\n\n---\nQUESTION:\n{q_warm}",
        grader_type="exact_substrings",
        expected={"substrings": [ans_warm]},
        metadata={"cache_pair": cache_key, **meta},
    )


def build_tier3_effort_sweep(config: RunConfig) -> Iterator[EvalCase]:
    """Sweep reasoning_effort across low, high, and max on a hard real 3-company SEC XBRL reconciliation."""
    target_tokens = min(1_000_000, max(config.context_ladder))
    cache_key = f"savant-eval-irl-effort-{config.seed}-{target_tokens}"
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)

    if target_tokens >= 300_000:
        sec_docs = packer.load_sec_documents()
        tickers = ("NVDA", "AMD", "MSFT")
        anchors: list[RealDocument] = []
        ratios: list[float] = []
        per_company_meta: dict[str, dict[str, object]] = {}
        required_citations: list[str] = []

        for tk in tickers:
            rev_doc, rev_fact, rev_str = _latest_10k_with_xbrl(config.data_dir, sec_docs, tk, "revenue")
            _, rd_fact, rd_str = _latest_10k_with_xbrl(config.data_dir, sec_docs, tk, "rd_expense")
            rd_pct = (rd_fact.val / rev_fact.val) * 100.0
            anchors.append(rev_doc)
            ratios.append(rd_pct)
            required_citations.extend([tk, rev_str])
            per_company_meta[tk] = {
                "filing": rev_doc.label,
                "end": rev_fact.end,
                "revenue_m": rev_str,
                "rd_m": rd_str,
                "rd_pct": round(rd_pct, 2),
            }

        expected_avg_rd_pct = round(sum(ratios) / len(ratios), 2)
        corpus, meta = packer.pack(
            files=sec_docs,
            target_tokens=target_tokens,
            anchor_docs=anchors,
            anchor_positions=[0.14, 0.50, 0.86],
            seed_offset=3201,
            domain_hint="sec",
        )
        system_prompt = (
            "You are a quantitative equity analyst. Compute exact audited financial ratios across "
            "multiple real SEC Form 10-K filings buried in the archive. "
            'Return strictly JSON: `{"value": <float unweighted mean R&D % of revenue rounded to 2 decimals>, '
            '"per_company": {"NVDA": <float>, "AMD": <float>, "MSFT": <float>}, '
            '"citations": ["NVDA ...", "AMD ...", "MSFT ..."]}`.'
        )
        user_question = (
            "Using the latest Form 10-K filings present above for NVIDIA (NVDA), AMD (AMD), and Microsoft (MSFT) "
            f"({per_company_meta['NVDA']['filing']}, {per_company_meta['AMD']['filing']}, "
            f"{per_company_meta['MSFT']['filing']}):\n"
            "1) For each company's latest audited fiscal year in its Form 10-K, extract exact Total Revenue and "
            "Research & Development Expense (in $ millions) and compute `R&D Intensity (%) = (R&D / Revenue) * 100`.\n"
            "2) Return `value` equal to the unweighted arithmetic mean of those three companies' R&D intensities "
            "(in percentage points, rounded to 2 decimal places), citing each company's exact latest annual revenue."
        )
        grader_type = "numeric_reconciliation"
        expected_payload: dict[str, object] = {
            "expected_value": expected_avg_rd_pct,
            "rel_tolerance": 0.005,
            "abs_tolerance": 0.06,
            "required_citations": required_citations,
        }
        response_fmt: dict[str, object] | None = {"type": "json_object"}
        extra_meta: dict[str, object] = {"effort_sweep": True, "companies": per_company_meta}
    else:
        # Small smoke/mock budget (<300K): real 4-hop AST codebase trace
        repo_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
        doc_by_label = {d.label: d for d in repo_docs}
        st_ast = analyze_repo_ast(config.data_dir / "repos" / "starlette")
        chains = st_ast.find_multihop_chains(min_hops=4, max_chains=3)
        chosen = next((c for c in chains if all(h["file"] in doc_by_label for h in c.hops[:4])), None)
        if chosen is None:
            raise FileNotFoundError("Could not build 4-hop AST chain from data/repos/starlette.")
        h1, h2, h3, h4 = chosen.hops[:4]
        corpus, meta = packer.pack(
            files=repo_docs,
            target_tokens=target_tokens,
            anchor_docs=[doc_by_label[h["file"]] for h in (h1, h2, h3, h4)],
            anchor_positions=[0.10, 0.37, 0.65, 0.90],
            seed_offset=3201,
            domain_hint="repos",
        )
        system_prompt = "Trace exact cross-file Python symbol dependencies strictly from the provided source files."
        user_question = (
            f"Starting from `{h4['symbol']}` in `{h4['file']}`, trace the 4-file dependency chain backwards "
            f"to `{h1['symbol']}` in `{h1['file']}`. List both intermediate symbols and their exact file paths."
        )
        grader_type = "exact_substrings"
        expected_payload = {"substrings": [h2["symbol"], h2["file"], h3["symbol"], h3["file"]]}
        response_fmt = None
        extra_meta = {"effort_sweep": True, "chain": chosen.summary}

    for effort in (ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX):
        yield EvalCase(
            case_id=f"t3_effort_{effort.value}_{format_tokens(target_tokens)}",
            suite="tier3_effort_sweep",
            tier=Tier.TIER3_SYSTEMS,
            bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
            title=f"IRL Reasoning Effort Sweep: {effort.value} ({format_tokens(target_tokens)})",
            target_context_tokens=target_tokens,
            reasoning_effort=effort,
            max_tokens=config.max_tokens,
            prompt_cache_key=cache_key,
            cache_phase="cold" if effort == ReasoningEffort.LOW else "warm",
            system_prompt=system_prompt,
            user_prompt=f"{corpus}\n\n---\nQUESTION:\n{user_question}",
            response_format=response_fmt,
            grader_type=grader_type,
            expected=expected_payload,
            metadata={**extra_meta, **meta},
        )


def build_tier3_ceiling(config: RunConfig) -> Iterator[EvalCase]:
    """Push right to Savant 1.4's 3.5M-3.95M token ceiling using pure unmodified OSS repositories."""
    effort = config.efforts[0]
    packer = RealCorpusPacker(config.data_dir, seed=config.seed)
    repo_docs = packer.load_repo_documents(repos=["fastapi", "pydantic", "starlette"])
    doc_by_label = {d.label: d for d in repo_docs}

    st_ast = analyze_repo_ast(config.data_dir / "repos" / "starlette")
    chains = st_ast.find_multihop_chains(min_hops=4, max_chains=5)
    chosen = next((c for c in chains if all(h["file"] in doc_by_label for h in c.hops[:4])), None)
    if chosen is None:
        raise FileNotFoundError(
            "Could not discover a 4-hop AST chain in data/repos/starlette. Run `uv run savant-eval fetch repos`."
        )
    h1, h2, h3, h4 = chosen.hops[:4]
    anchor_docs = [doc_by_label[h["file"]] for h in (h1, h2, h3, h4)]
    hop_positions = [0.04, 0.35, 0.67, 0.96]

    for target_tokens in config.tier3_ceiling_tokens:
        corpus, meta = packer.pack(
            files=repo_docs,
            target_tokens=target_tokens,
            anchor_docs=anchor_docs,
            anchor_positions=hop_positions,
            seed_offset=3301,
            domain_hint="repos",
        )
        payload_mb = round(len(corpus.encode("utf-8")) / (1024 * 1024), 2)
        yield EvalCase(
            case_id=f"t3_ceiling_{format_tokens(target_tokens)}_{effort.value}",
            suite="tier3_ceiling",
            tier=Tier.TIER3_SYSTEMS,
            bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
            title=f"IRL 4M Ceiling AST Multi-Hop Probe ({format_tokens(target_tokens)}, {payload_mb} MiB, {effort.value})",
            target_context_tokens=target_tokens,
            reasoning_effort=effort,
            max_tokens=config.max_tokens,
            system_prompt=(
                "Answer strictly from the provided multi-repository Python codebase. "
                "Trace the complete 4-file dependency chain from start to end and return strictly JSON: "
                '`{"hop4_symbol": "...", "hop3_symbol": "...", "hop3_file": "...", '
                '"hop2_symbol": "...", "hop2_file": "...", "hop1_symbol": "..."}`.'
            ),
            user_prompt=(
                f"{corpus}\n\n---\nQUESTION:\n"
                f"Starting from `{h4['symbol']}` in `{h4['file']}`, trace the real 4-file cross-module "
                f"dependency chain backwards through its imported symbols until you reach `{h1['symbol']}` "
                f"(defined in `{h1['file']}`). Return the exact intermediate symbols and file paths in JSON."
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
                "ceiling_probe": True,
                "payload_mb": payload_mb,
                "chain_summary": chosen.summary,
                **meta,
            },
        )
