# `savant-eval`

A **100% real-world, zero-synthetic 4M-token evaluation suite** for **SubQ Savant 1.4** (`subq-savant-1.4`).

Instead of hiding fake passphrases inside generated filler text, `savant-eval` packs **whole, unmodified real-world documents**—open-source Python codebases, SEC EDGAR filings, material contracts, arXiv papers, extracted paper charts, and GitHub issue threads—up to **3.9M tokens** and grades every answer programmatically against **verifiable ground truth** (Python `ast`, isolated `pytest` runs, official SEC XBRL JSON, and verbatim source checks).

> Want a simple, step-by-step walkthrough of how every piece works under the hood? Read **[docs/GUIDE.md](docs/GUIDE.md)**.

---

## Why `savant-eval`?

- **Zero synthetic data:** Every prompt is built from unmodified, unchopped public files (~15.9M BPE tokens across 8 real-world data categories). If local `data/` doesn't have enough tokens for a test, the harness stops with a clear error instead of generating fake filler.
- **Programmatic grading (no guesswork):** Answers are verified by real tooling—Python AST analysis, isolated `git` + `pytest` worktrees on real historical bugfix commits, official SEC XBRL numbers, JSON Schema validation, and verbatim character-for-character quote matching.
- **Built for Savant 1.4's 4M window:** Automatically handles SubQ API constraints, token-per-minute pacing, >22 MiB Files API failover, prompt caching benchmarks, cost estimation, spend caps (`--budget`), crash-safe resuming (`--resume`), and a live browser log viewer (`savant-eval ui`).

---

## Quickstart

### 1. Install dependencies
Requires Python `3.11–3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
cp .env.example .env
```

Open `.env` and add your `SUBQ_API_KEY` (and optionally `SEC_USER_AGENT` / `GITHUB_TOKEN`).

### 2. Download real-world corpora (`data/`)
```bash
# Download all 8 real-world datasets (~15.9M tokens total)
uv run savant-eval download all

# Or pick specific categories interactively / check 4M readiness
uv run savant-eval download --interactive
uv run savant-eval download --status
```

### 3. Dry-run for $0 (verify everything before spending credits)
```bash
# Preview exact case counts, token volume, and estimated USD cost
uv run savant-eval estimate -c configs/full_suite.yaml

# Run the entire 3-tier pipeline locally with MockProvider ($0 cost)
uv run savant-eval run -c configs/quick.yaml --mock
```

### 4. Run live against SubQ Savant 1.4
```bash
# 1. Verify API key, streaming TTFT, and reasoning telemetry
uv run savant-eval ping

# 2. (Optional) Start the live runner dashboard at http://127.0.0.1:8765
uv run savant-eval ui --port 8765

# 3. Run a preset
uv run savant-eval run -c configs/quick.yaml           # ~25 cases (~$0.21)
uv run savant-eval run -c configs/ladder_full.yaml     # 32K -> 3.9M ladder
uv run savant-eval run -c configs/full_suite.yaml      # All 14 suites, 70 cases (~$9.44)
```

---

## What Gets Tested (14 Suites Across 3 Tiers)

### Tier 1 — Context-Length & Sparse-Attention Ladder (`32K → 3.5M` tokens)
Tests whether retrieval, reasoning, aggregation, and honesty hold up as context grows 100x.

| Suite | What it tests | Ground truth |
| :--- | :--- | :--- |
| `tier1_niah` | Finds a real metric inside a target SEC `10-Q` (or code module `<128K`) placed at `5%, 25%, 50%, 75%, 95%` depth among same-genre distractors | SEC XBRL / Python AST |
| `tier1_multihop` | Follows a real 4-file dependency chain (`Address → HTTPConnection → AuthenticationBackend → AuthenticationMiddleware`) spread across `8%..92%` depth | Python AST |
| `tier1_aggregation` | Finds **every** file importing an internal symbol (`PydanticUserError` / `Request`) scattered across `4%..96%` depth | Live Python AST (Set F1 + exact count) |
| `tier1_overrides` | Tracks a real company's sequential quarterly `10-Q` filings (or `CHANGELOG.md` at `32K`) to report the timeline and latest value | SEC XBRL / Changelog |
| `tier1_abstention` | Mixes answerable questions with deliberately excluded famous companies (`AAPL`, `TSLA`) or libraries (`pydantic`) to catch pretraining-memory leaks | `NOT_IN_CONTEXT` + `anti_parametric_check` |

### Tier 2 — Real-World Long-Context Workflows (`1.5M–2.0M` tokens)
Tests realistic, end-to-end professional tasks on unmodified multi-megabyte corpora.

| Suite | Context | What it tests | Ground truth |
| :--- | :--- | :--- | :--- |
| `tier2_code` | `2.0M` | **1)** Real git-reverted Starlette bug hunt (no hints, tests hidden) graded on localization (`find_bug`) + real `pytest` patch execution (`fix_bug`); **2)** `FieldInfo` blast-radius; **3)** Repo-wide env-var audit | Isolated `git` + `pytest` worktree & Python AST |
| `tier2_legal` | `1.5M` | Extracts structured obligations (governing law, amendment status, exhibit type) and verbatim quotes from 8 real SEC `EX-10.*` contracts inside 36 filings | JSON Schema + exact verbatim quote match |
| `tier2_finance` | `2.0M` + PDF | Cross-company GAAP Gross Margin spread across 30 SEC filings + native Microsoft Annual Report PDF + YoY `10-K` filing diff | Official SEC XBRL JSON (`±0.06 pp`) + quotes |
| `tier2_science` | `1.5M` | Synthesizes 40 real arXiv papers from 81 packed papers, explicitly measuring **middle-third** coverage | `catalog.json` + regex benchmarks + quotes |
| `tier2_multimodal` | `1.5M` + PNG | Reads a real extracted arXiv figure PNG (ID removed) and links it to its source paper buried at `82%` depth among 70+ papers | Real paper metadata + text verification |
| `tier2_agentic` | `1.5M` + 10 tools | Diagnoses a real GitHub issue thread + traceback (`39%` depth), obeys `[AUDIT-TRACE-991]`, refuses a forbidden destructive tool, and calls the right remediation tool | Strict tool-call & argument verification |

### Tier 3 — Systems, Caching, Reasoning Effort & 3.9M Ceiling
Tests real-world deployment economics, latency scaling, and upper-limit stability.

| Suite | Context | What it tests |
| :--- | :--- | :--- |
| `tier3_cache` | `2.0M` | Sends two distinct XBRL questions against a byte-identical 31-filing SEC prefix to measure cold vs. warm cache hit ratio and TTFT speedup |
| `tier3_effort_sweep` | `1.0M` | Runs a hard 3-company audited `10-K` R&D intensity reconciliation (`NVDA`, `AMD`, `MSFT`) across `low`, `high`, and `max` reasoning effort |
| `tier3_ceiling` | `3.5M` & `3.9M` | Packs `3,477`–`3,847` real OSS repo files (`14.8–16.5 MiB`) with a 4-hop AST chain spanning `3.9% → 95.8%` depth |

---

## 100-Point Scorecard

Every completed run generates `scorecard.json`, `report.md`, a standalone `report.html` dashboard, and Matplotlib PNG charts inside `results/<run_id>/`.

| Scorecard Bucket | Weight | What it measures |
| :--- | :---: | :--- |
| Effective Context & Sparse Stress Tests | **30 pts** | Tier 1 retrieval, 4-hop tracing, repo aggregation, overrides, and 3.9M ceiling |
| Real-World Domain Accuracy | **30 pts** | Tier 2 coding (`find_bug`/`fix_bug`), finance, science, and multimodal tasks |
| Calibration & Honesty | **15 pts** | Abstention accuracy, anti-parametric honesty, and verbatim citation accuracy |
| Instruction & Tool/JSON Adherence | **10 pts** | Legal JSON Schema compliance and agentic tool/policy adherence |
| Efficiency & Economics | **15 pts** | Subquadratic TTFT scaling, prompt-cache hit ratio, and cost per correct answer |

---

## CLI Commands & Presets

| Command | Purpose |
| :--- | :--- |
| `uv run savant-eval download all` | Download all 8 real-world corpora into `data/` (supports `--interactive`, `--status`, `--force`, or individual categories) |
| `uv run savant-eval suites` | List all 14 suites and group aliases (`tier1`, `tier2`, `tier3`, `all`) |
| `uv run savant-eval ping` | Smoke-test `SUBQ_API_KEY`, streaming TTFT, and `reasoning_tokens` |
| `uv run savant-eval estimate -c <yaml>` | Show exact case count, token volume, and estimated USD cost before running |
| `uv run savant-eval run -c <yaml>` | Run an evaluation (supports `--mock`, `--budget 15.0`, `--resume results/.../results.jsonl`, `-s`, `-l`, `-e`) |
| `uv run savant-eval ui --port 8765` | Open the live SSE streaming logs and progress web dashboard |
| `uv run savant-eval report <results.jsonl>` | Regenerate the scorecard, charts, Markdown report, and HTML dashboard |

### Built-In Config Presets (`configs/`)

| Preset | Context Range | Cases | Est. Live Cost | Best for |
| :--- | :--- | :---: | :---: | :--- |
| [`configs/quick.yaml`](configs/quick.yaml) | `32K – 180K` | 25 | ~\$0.21 | Fast end-to-end smoke test across all 3 tiers |
| [`configs/ladder_full.yaml`](configs/ladder_full.yaml) | `32K – 3.9M` | 59 | ~\$7.90 | Full SSA scaling ladder, cache, effort sweep, and 3.9M ceiling |
| [`configs/full_suite.yaml`](configs/full_suite.yaml) | `32K – 3.9M` | 70 | ~\$9.44 | Complete 3-tier benchmark + full 100-point scorecard |

---

## Built-In Savant 1.4 API Guardrails

The provider (`src/savant_eval/providers/subq.py`) enforces Savant 1.4's API rules automatically:
- Omits `temperature` (prevents `400 unsupported_value`).
- Restricts `reasoning_effort` to `{"low", "high", "max"}`.
- Never combines `tools` and `response_format` in the same request.
- Sends images and PDFs strictly via base64 data URIs or the SubQ Files API.
- Sets generous `max_tokens` (`16384–32768`) since hidden `reasoning_tokens` share `max_tokens`.
- Paces requests against SubQ's `5,000,000` input TPM limit and automatically switches to the Files API + Responses API if a payload exceeds `22 MiB`.

---

## Project Layout

```text
savant-eval/
├── configs/                   # YAML run presets (quick, ladder_full, full_suite)
├── docs/
│   └── GUIDE.md               # Plain-English deep dive into every component & suite
├── src/savant_eval/
│   ├── cli.py                 # Typer CLI (`savant-eval`)
│   ├── config.py              # Pydantic models for configs, cases, usage, and results
│   ├── corpora/               # Real-world downloaders, RealCorpusPacker, and 4 oracles
│   ├── suites/                # 14 zero-synthetic IRL suites (Tiers 1, 2, and 3)
│   ├── providers/             # SubQ Savant 1.4 client, MockProvider, and BaseProvider
│   ├── grading/               # Deterministic graders, optional judge, 100-pt scorecard
│   ├── runner.py              # Resumable JSONL runner & pre-flight cost estimator
│   ├── live_ui.py             # Live SSE browser dashboard (`savant-eval ui`)
│   ├── reporting.py           # Matplotlib charts, Markdown report, standalone HTML report
│   └── token_utils.py         # Exact `o200k_base` BPE token counting & payload sizing
└── tests/
    ├── fixtures/              # Tiny (<70 KB) real public excerpts for offline pytest
    └── test_*.py              # Unit + end-to-end tests (`uv run pytest`)
```

---

## Development & Offline Verification

```bash
uv run ruff check src tests
uv run pytest
```
