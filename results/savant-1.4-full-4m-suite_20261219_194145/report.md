# SubQ Savant 1.4 — 4M Context Evaluation Report

- **Scorecard Total:** `45.58 / 55` (`82.9%`)
- **Completed Cases:** `9 / 9` (Pass Rate: `88.9%`)
- **Total Spend:** `$1.5852` | **Cost / Correct:** `$0.1981`
- **Prompt Tokens:** `15,756,426` (Cached: `0`)
- **Reasoning Token Share:** `67.4%` of completion tokens

## 100-Point Scorecard

| Category | Weight | Earned | Score | Cases Passed | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Effective Context & Sparse Stress Tests | 30 | 0.00 | 0.0% | 0/0 | Not evaluated in this run |
| Real-World Domain Accuracy | 30 | 27.48 | 91.6% | 7/8 | 7/8 passed (avg score 91.6%) |
| Calibration & Honesty | 15 | 0.00 | 0.0% | 0/0 | Not evaluated in this run |
| Instruction & Tool/JSON Adherence | 10 | 10.00 | 100.0% | 1/1 | 1/1 passed (avg score 100.0%) |
| Efficiency & Economics | 15 | 8.10 | 54.0% | 0/0 | Cost/correct=$0.198, cache_hit=n/a, TTFT/1M=40.83s |

## Charts

### 100-Point Scorecard
![100-Point Scorecard](charts/scorecard_breakdown.png)

### TTFT Latency Scaling & Cache
![TTFT Latency Scaling & Cache](charts/ttft_scaling.png)

## Case-by-Case Ledger

| Case ID | Suite | Context | Effort | Status | Score | TTFT (s) | Reasoning Tok | Cost ($) | Notes |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `t2_code_bughunt_1.5M_high` | tier2_code | 1.5M | high | **FAIL** | 0.350 | 143.40 | 5824 | $0.1839 | patch_applied=False, pytest_passed=False |
| `t2_code_blastradius_1.5M_high` | tier2_code | 1.5M | high | **PASS** | 1.000 | 52.67 | 529 | $0.1795 | OK |
| `t2_code_deadflags_1.5M_high` | tier2_code | 1.5M | high | **PASS** | 1.000 | 40.19 | 448 | $0.1814 | OK |
| `t2_legal_dataroom_2M_high` | tier2_legal | 2M | high | **PASS** | 0.978 | 88.52 | 2093 | $0.1876 | OK |
| `t2_finance_reconcile_2M_high` | tier2_finance | 2M | high | **PASS** | 1.000 | 89.99 | 1400 | $0.1871 | OK |
| `t2_finance_drift_2M_high` | tier2_finance | 2M | high | **PASS** | 1.000 | 55.87 | 1454 | $0.1872 | OK |
| `t2_science_synthesis_40p_1.5M_high` | tier2_science | 1.5M | high | **PASS** | 1.000 | 48.20 | 317 | $0.1655 | OK |
| `t2_multimodal_xref_1.5M_high` | tier2_multimodal | 1.5M | high | **PASS** | 1.000 | 47.54 | 733 | $0.1614 | OK |
| `t2_agentic_toolcall_1.5M_high` | tier2_agentic | 1.5M | high | **PASS** | 1.000 | 43.46 | 72 | $0.1516 | OK |
