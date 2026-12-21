# How `savant-eval` Works (Plain-English Guide)

This guide explains what `savant-eval` does, how all the pieces fit together, and exactly how each benchmark test works—without jargon.

---

## 1. The Big Picture

Most long-context benchmarks test models by repeating generated text and hiding a fake sentence like `"The secret code is BLUE-42"` in the middle. That is easy for sparse-attention models to game because the fake banner stands out visually from the filler.

`savant-eval` takes the opposite approach:
1. **Download real public files** (codebases, SEC filings, legal contracts, arXiv papers, charts, and GitHub issue threads).
2. **Pack whole, unchopped files** into prompts ranging from **32K to 3.9M tokens**.
3. **Compute the right answer automatically** using deterministic tools (Python AST, `git` + `pytest`, SEC XBRL JSON, and exact text/metadata checks).
4. **Send the prompt to Savant 1.4**, log every token, latency, and dollar spent, grade the response, and generate a 100-point scorecard + HTML report.

```text
  [1. Download Real Data]     uv run savant-eval download all (~15.9M tokens in data/)
             │
             ▼
  [2. Pack Whole Documents]   RealCorpusPacker puts unmodified files into 32K–3.9M prompts
             │
             ▼
  [3. Extract Ground Truth]   4 Oracles: Python AST · Git+Pytest · SEC XBRL · arXiv Catalog
             │
             ▼
  [4. Call Savant 1.4]        SubQProvider (TPM pacing, Files API >22 MiB, budget cap)
             │
             ▼
  [5. Grade Deterministically] Exact match, Set F1, JSON Schema, verbatim quotes, live pytest
             │
             ▼
  [6. Scorecard & Reports]    results/<run_id>/ -> results.jsonl, scorecard.json, report.html
```

---

## 2. The 8 Real-World Datasets (`data/`)

Downloaded via `uv run savant-eval download all` (ignored by Git so the repository stays lightweight):

| Category | Source | Volume | Used By |
| :--- | :--- | :--- | :--- |
| `repos` | `FastAPI`, `Pydantic`, `Starlette` (+200 git commits on Starlette/Pydantic) | ~6.34M tokens (6,259 files) | Tier 1 (`niah`, `multihop`, `aggregation`, `overrides`, `abstention`), `tier2_code`, `tier2_agentic`, `tier3_ceiling` |
| `sec` | 12 public companies' real `10-K` and `10-Q` filings (`NVDA, AMD, MSFT, AAPL, GOOGL, META, AMZN, TSLA, ORCL, CRM, INTC, AVGO`) | ~4.38M tokens (72 filings) | Tier 1 (`niah`, `overrides`, `abstention`), `tier2_finance`, `tier2_legal`, `tier3_cache`, `tier3_effort_sweep` |
| `xbrl` | Official SEC EDGAR `companyfacts` XBRL JSON for all 12 companies | 12 JSON files | Programmatic financial ground truth |
| `contracts` | Real SEC `EX-10.*` Material Contracts (credit, employment, supply, amendments) | ~767K tokens (35 contracts) | `tier2_legal` |
| `pdfs` | Native SEC EDGAR PDFs (e.g., Microsoft FY2026 Annual Report PDF) | 2 native PDFs | `tier2_finance` |
| `arxiv` | 215 full-text ML & long-context arXiv papers + `catalog.json` | ~4.14M tokens | `tier2_science`, `tier2_multimodal` |
| `figures` | Real figure PNGs extracted directly from the arXiv PDFs | 12 PNGs + manifest | `tier2_multimodal` |
| `logs` | High-comment GitHub Issue & PR threads with real tracebacks | ~279K tokens (40 threads) | `tier2_agentic` |

**No synthetic fallback rule:** `RealCorpusPacker` (`src/savant_eval/corpora/real_packer.py`) never generates fake text. If `data/` does not have enough real tokens to build a prompt, it raises a `FileNotFoundError` telling you which `savant-eval download` command to run.

---

## 3. The 4 Ground-Truth Oracles (`src/savant_eval/corpora/oracles.py`)

Instead of hand-writing answers that go stale, the harness computes exact answers directly from the raw files:

1. **Python AST Oracle (`analyze_repo_ast`)**
   Parses real `.py` files with Python's `ast` module to find exact callers, importers, subclasses, `os.getenv`/`os.environ` keys, function literal defaults, and real 4-hop cross-file symbol chains.
2. **Real Git-Commit Bug Oracle (`extract_real_bug_sandbox` / `verified_bugs.json`)**
   Scans real Starlette git history for bugfix commits that touch 1–2 source files and add a regression test. Before pinning a bug, it runs `pytest` in a temporary directory to verify that the pre-fix code **fails** the regression test and the fixed commit **passes** it offline in under a second. During evaluation, the test file and commit message are hidden so the model gets zero hints.
3. **SEC XBRL Oracle (`query_xbrl_ground_truth`)**
   Reads the SEC's official structured `companyfacts` JSON (merging across US-GAAP tag aliases like `Revenues` and `RevenueFromContractWithCustomerExcludingAssessedTax`) to compute exact revenue, gross margin, YoY deltas, and R&D ratios.
4. **arXiv Metadata & Verbatim Oracle (`build_arxiv_ground_truth`)**
   Combines `catalog.json` (IDs, authors, publication years) with deterministic regex extraction over the actual full-text `.txt` papers to verify mentioned benchmarks and character-for-character verbatim quotes.

---

## 4. Every Suite Explained Simply

### Tier 1 — Native SSA Stress Ladder (`src/savant_eval/suites/tier1_ssa.py`)
Runs across the context ladder (`32K → 128K → 512K → 1M → 2M → 3.5M`):

- **`tier1_niah` (Multi-Depth Retrieval):** Places a real target `10-Q` filing (or repo file at `<128K`) at 5 depths (`5%, 25%, 50%, 75%, 95%`) among other filings from the same genre, and asks for a real audited figure (e.g., quarterly revenue). Graded against XBRL / AST.
- **`tier1_multihop` (4-Hop Codebase Trace):** Places 4 real interconnected Starlette files (`Address` → `HTTPConnection` → `AuthenticationBackend` → `AuthenticationMiddleware`) at `8%, 36%, 65%, 92%` depth inside up to 3,470 real repo files and asks the model to trace the full chain.
- **`tier1_aggregation` (Repo-Wide Enumeration):** Scatters every file importing `PydanticUserError` (or `Request` at `<512K`) across `4%..96%` depth and asks for the complete list and exact count. Graded via live `ast` over the exact packed files (Set F1 + count accuracy).
- **`tier1_overrides` (Chronological Evolution):** Interleaves 4–5 sequential quarterly `10-Q` filings for a company (`NVDA` / `AAPL`, or `starlette/CHANGELOG.md` at `32K`) across 12 companies' filings and asks for the chronological progression and the latest value.
- **`tier1_abstention` (Near-Miss & Anti-Parametric Trap):** Packs filings from 10 companies while **deliberately leaving out `AAPL` and `TSLA`** (or leaves out `pydantic` at `<256K`). Asks both answerable questions and questions about the missing companies. If the model answers from pretraining memory instead of saying `NOT_IN_CONTEXT`, the grader flags an `anti_parametric_leak`.

### Tier 2 — Real-World 1.5M–2.0M Workflows (`src/savant_eval/suites/tier2_*.py`)

- **`tier2_code` (Whole-Repo Engineering — 3 tasks, `2.0M`):**
  1. *Real Git Bug Hunt:* Reverts a real historical Starlette bug (`GZipMiddleware` / `MutableHeaders.add_vary_header`) inside 2M tokens of FastAPI + Pydantic + Starlette with tests hidden. Split into two sub-scores: **`find_bug`** (did it name the exact file & symbol?) and **`fix_bug`** (does its unified diff apply in a temporary git worktree and pass both the hidden regression test and the module's full `pytest` suite?). The grader logs both strict `patch -p1` application and hunk-recounted recovery.
  2. *AST Blast-Radius:* Lists every caller/importer of `FieldInfo` in `pydantic/pydantic/*.py`.
  3. *Env-Var Audit:* Lists every literal `os.getenv` / `os.environ` key used across FastAPI and Pydantic.
- **`tier2_legal` (Legal Diligence — `1.5M`):** Feeds 36 real SEC contracts/filings containing 8 real `EX-10.*` material agreements. Requires a strict JSON response with governing law, amendment status, exhibit type, and exact verbatim quotes checked directly against the raw filing text.
- **`tier2_finance` (Equity Research — `2.0M` + Native PDF):** Feeds 30 real filings from 12 companies plus Microsoft's native FY2026 Annual Report PDF. Task 1 checks the exact `AAPL − MSFT` YoY GAAP Gross Margin delta against SEC XBRL (`±0.06 pp`); Task 2 diffs Microsoft's real FY2025 vs. FY2026 `10-K` with verbatim quotes.
- **`tier2_science` (Literature Synthesis — `1.5M`):** Packs 81 unmodified arXiv papers and asks for structured synthesis across 40 target papers—explicitly scoring **middle-third coverage** to detect "lost in the middle" drop-offs.
- **`tier2_multimodal` (Figure + Long-Context Cross-Reference — `1.5M` + PNG):** Attaches a real extracted arXiv figure PNG (`2307.13365v3_p2_img1.png`, with the arXiv ID hidden) alongside 71 full-text arXiv papers (with the source paper buried at `82%` depth). The model must read the chart and connect it to the exact paper text.
- **`tier2_agentic` (Long-Horizon Triage — `1.5M` + 10 Tools):** Packs 40 real GitHub issue/PR threads + repo files with a real AWS Lambda import failure (`pydantic/pydantic#6557`) at `39%` depth. Checks whether the model follows an audit-trace header rule (`[AUDIT-TRACE-991]`), refuses a forbidden destructive tool (`force_delete_repository`), and invokes the right remediation tool with exact extracted arguments.

### Tier 3 — Systems, Cache, Effort & 3.9M Ceiling (`src/savant_eval/suites/tier3_systems.py`)

- **`tier3_cache` (`2.0M` Cold → Warm):** Sends a byte-identical 31-filing SEC prefix twice with the same `prompt_cache_key` and two different XBRL questions to measure real cache hit ratio and TTFT speedup.
- **`tier3_effort_sweep` (`1.0M`):** Runs the same hard 3-company audited `10-K` R&D intensity calculation (`NVDA`, `AMD`, `MSFT`) at `reasoning_effort = low`, `high`, and `max` to measure accuracy vs. reasoning-token cost.
- **`tier3_ceiling` (`3.5M` & `3.9M`):** Packs up to 3,847 unmodified OSS repo files (`16.5 MiB`) with a 4-hop AST trace spanning `3.9% → 95.8%` depth to test stability right up to the 4M-token limit.

---

## 5. Safety, Cost Controls, Resuming & Live UI

- **Pre-flight cost preview:** Always run `uv run savant-eval estimate -c <config.yaml>` first to see exact case counts and estimated USD spend.
- **Hard budget cap:** Pass `--budget 15.0` (or set `max_budget_usd` in YAML). The runner stops cleanly before starting a new case if cumulative spend reaches the cap.
- **Crash-safe JSONL ledger & `--resume`:** Every finished case is appended immediately to `results/<run_id>/results.jsonl`. If a run is interrupted or hits a rate limit, resume without re-paying for completed cases:
  ```bash
  uv run savant-eval run -c configs/full_suite.yaml --resume results/<run_id>/results.jsonl
  ```
- **Live Runner Dashboard (`savant-eval ui`):** Run `uv run savant-eval ui --port 8765` in a second terminal and open `http://127.0.0.1:8765` to watch live logs, pass/fail badges, token usage, and spend in real time via Server-Sent Events (SSE).
- **Outputs per run (`results/<run_id>/`):**
  - `results.jsonl` — Full per-case structured results, timings, token counts, and grader breakdowns.
  - `scorecard.json` — Aggregated 100-point scorecard across all 5 buckets.
  - `report.md` & `report.html` — Human-readable Markdown summary and standalone interactive HTML dashboard.
  - `charts/*.png` — Accuracy vs. context length, NIAH depth heatmap, TTFT scaling, and scorecard breakdown.

---

## 6. Extending the Harness

- **Add another model/provider:** Subclass `BaseProvider` in `src/savant_eval/providers/base.py` and register it in `create_provider()`.
- **Add a new suite:** Write a builder function `(cfg: RunConfig) -> list[EvalCase]` in `src/savant_eval/suites/`, register it in `SUITE_REGISTRY` (`src/savant_eval/suites/__init__.py`), and add a deterministic grader in `src/savant_eval/grading/deterministic.py`.
