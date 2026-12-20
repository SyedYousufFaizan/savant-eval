# `savant-eval` — Complete 4M-Context Evaluation Suite & Harness for SubQ Savant 1.4

A rigorous, deterministic evaluation harness built specifically to stress-test **SubQ Savant 1.4** (`subq-savant-1.4`) and its **Subquadratic Sparse Attention (SSA)** architecture across its full **4,194,304-token** context window.

Rather than hiding one passcode in repeated lorem ipsum, `savant-eval` probes both what SSA claims to excel at **and** the exact failure modes where sparse routers silently drop information — from `32K` all the way to `3.9M` tokens.

---

## Architecture & What's Included

### Tier 1 — Sparse-Attention (SSA) Stress Tests (`32K → 3.5M` Ladder)
1. **Multi-Depth NIAH (`tier1_niah`)**: Probes `5%, 25%, 50%, 75%, 95%` depth across high-entropy realistic enterprise docs + semantic near-miss distractors.
2. **4-Hop Transitive Chain (`tier1_multihop`)**: Links 4 distant clues (`9% → 37% → 66% → 92%`) with **zero lexical overlap** between the prompt and intermediate hops.
3. **Global Aggregation / Counting (`tier1_aggregation`)**: Scatters 25–40 subtle targets + decoys across the full context to expose sparse attention budget caps. Graded by exact **Set Precision / Recall / F1 + exact count**.
4. **Chronological State Overrides (`tier1_overrides`)**: 7 superseding policy directives across the full context, baited with repeated salient archival references to an older value.
5. **Unanswerable / Abstention Trap (`tier1_abstention`)**: Mixes answerable controls with sneaky near-miss traps (`Protocol v2.4` when only `v2.3` exists) to quantify hallucination vs. calibrated abstention.

### Tier 2 — Real-World 4M Workflows (Hybrid Real + Deterministic Corpora)
- **A. Whole-Repo Software Engineering (`tier2_code`)**:
  - 3-module cross-file bug hunt graded by applying the model's unified diff and running **real `pytest`**
  - Whole-repo blast-radius call-site analysis (Set F1)
  - Dead/misnamed feature-flag audit against `deploy/prod.yaml` (Set F1)
- **B. Legal M&A Data Room (`tier2_legal`)**: Cross-document addendum overrides + strict JSON Schema Obligation Matrix + **programmatic verbatim quote substring checks** against source documents.
- **C. Finance & Equity Research (`tier2_finance`)**: Multi-year FY2021–FY2025 filings + attached **native PDF exhibit** (`Exhibit 99.1`), graded on `±0.1%` numeric reconciliation & footnote accounting drift.
- **D. Scientific Literature Synthesis (`tier2_science`)**: 40-paper structured meta-table with explicit **middle-third coverage** tracking (exposing middle-dropping) + cross-paper contradiction mapping.
- **E. Multimodal Cross-Referencing (`tier2_multimodal`)**: High-DPI embedded telemetry PNG chart combined with a sovereign billing multiplier buried **1.3M+ tokens away** in text.
- **F. Long-Horizon Agentic Logs & Tool Calling (`tier2_agentic`)**: 500-turn server/agent log + 10 tool schemas testing token-#50 compliance adherence, forbidden-tool refusal, and exact root-cause remediation from Turn #114.

### Tier 3 — Systems, Caching, Reasoning Effort & 4M Ceiling
- **Prompt Cache Cold vs. Warm (`tier3_cache`)**: Back-to-back queries over the exact same 2M-token prefix using `prompt_cache_key` + `x-session-id` to measure `cached_tokens`, `$0.01/1M` input savings, and TTFT speedup.
- **Reasoning Effort Sweep (`tier3_effort_sweep`)**: Compares `low`, `high`, and `max` on identical context to chart accuracy vs. `reasoning_tokens` cost.
- **4M Ceiling Probe (`tier3_ceiling`)**: Pushes to `3.5M` and `3.9M` tokens, automatically switching to **SubQ Files API + Responses API** whenever inline payload exceeds `22 MiB` (safely under SubQ's `25 MiB` inline cap).

### Built-In SubQ Savant 1.4 API Guardrails
- Never sends `temperature != 1` (omits `temperature` to avoid `400 unsupported_value`).
- Enforces `reasoning_effort ∈ {"low", "high", "max"}` (never `"none"`).
- Prevents mixing `tools` and `response_format` in the same call.
- Encodes images strictly as base64 data URIs or Files API IDs (never URLs).
- Sliding-window token pacer respects SubQ's `5,000,000` input TPM / concurrent input token limits.
- Streaming JSONL ledger (`--resume`) + hard `--budget` spend cap.

---

## Quickstart

### 1. Install
```bash
uv sync --extra dev
cp .env.example .env
# Add your SUBQ_API_KEY to .env
```

### 2. Verify Setup (Zero-Cost Dry Run)
```bash
# Preview token counts and estimated USD spend for any config
uv run savant-eval estimate -c configs/full_suite.yaml

# Run the complete 3-tier pipeline offline with MockProvider ($0 cost)
uv run savant-eval run -c configs/quick.yaml --mock
```

### 3. Optional: Fetch Real Open-Source Repos, SEC Filings & arXiv Papers
```bash
# Downloads FastAPI/Starlette/Pydantic, SEC EDGAR 10-K/10-Q filings, and arXiv PDFs into data/
uv run savant-eval fetch all
```

### 4. Ping Live SubQ API & Run Live Benchmarks
```bash
# Verify SUBQ_API_KEY, streaming TTFT, and reasoning_tokens telemetry
uv run savant-eval ping

# Fast live smoke test (~$0.05)
uv run savant-eval run -c configs/quick.yaml

# Full 32K -> 3.9M SSA stress ladder (~$6-$10)
uv run savant-eval run -c configs/ladder_full.yaml

# Complete 3-Tier evaluation + 100-point scorecard (~$10-$15)
uv run savant-eval run -c configs/full_suite.yaml

# Resume an interrupted run without re-paying for completed cases
uv run savant-eval run -c configs/full_suite.yaml --resume results/<run_id>/results.jsonl

# Regenerate charts, Markdown report, and standalone HTML dashboard anytime
uv run savant-eval report results/<run_id>/results.jsonl
```

---

## Project Layout

```text
savant-eval/
├── configs/
│   ├── quick.yaml             # Fast 32K-128K smoke test across all 3 tiers
│   ├── ladder_full.yaml       # Full 32K -> 3.9M SSA decay ladder + caching + effort sweep
│   └── full_suite.yaml        # All 3 tiers + 100-point scorecard
├── src/savant_eval/
│   ├── config.py              # Pydantic schemas for cases, results, usage, and configs
│   ├── token_utils.py         # BPE token counting and payload-size estimation
│   ├── providers/             # SubQ Savant 1.4 provider, MockProvider, and pluggable BaseProvider
│   ├── corpora/               # High-entropy 4M haystack builder, real fetchers, PNG/PDF generators
│   ├── grading/               # Deterministic graders, blind pairwise LLM judge, 100-pt scorecard
│   ├── suites/                # Tier 1 SSA, Tier 2 (6 domains), and Tier 3 systems suites
│   ├── runner.py              # Resumable JSONL runner & pre-flight cost estimator
│   ├── reporting.py           # Matplotlib PNG charts, Markdown report, standalone HTML dashboard
│   └── cli.py                 # `savant-eval` Typer CLI
└── tests/                     # Pytest suite verifying generators, graders, guardrails, and E2E runs
```
