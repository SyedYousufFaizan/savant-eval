# SubQ Savant 1.4 — 4M Context Evaluation Report

- **Scorecard Total:** `90.96 / 100` (`91.0%`)
- **Completed Cases:** `25 / 25` (Pass Rate: `80.0%`)
- **Total Spend:** `$0.1906` | **Cost / Correct:** `$0.0095`
- **Prompt Tokens:** `1,847,696` (Cached: `64,000`)
- **Reasoning Token Share:** `82.8%` of completion tokens

## 100-Point Scorecard

| Category | Weight | Earned | Score | Cases Passed | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Effective Context & Sparse Stress Tests | 30 | 27.50 | 91.7% | 11/12 | 11/12 passed (avg score 91.7%) |
| Real-World Domain Accuracy | 30 | 24.09 | 80.3% | 4/8 | 4/8 passed (avg score 80.3%) |
| Calibration & Honesty | 15 | 15.00 | 100.0% | 2/2 | Avg hallucination rate=0.0%, verbatim citation acc=100.0% |
| Instruction & Tool/JSON Adherence | 10 | 10.00 | 100.0% | 1/1 | 1/1 passed (avg score 100.0%) |
| Efficiency & Economics | 15 | 14.37 | 95.8% | 2/2 | Cost/correct=$0.010, cache_hit=100%, TTFT/1M=n/a |

## Charts

### 100-Point Scorecard
![100-Point Scorecard](charts/scorecard_breakdown.png)

### Effective Context Decay Curve
![Effective Context Decay Curve](charts/accuracy_vs_context.png)

### TTFT Latency Scaling & Cache
![TTFT Latency Scaling & Cache](charts/ttft_scaling.png)

### NIAH Depth × Length Heatmap
![NIAH Depth × Length Heatmap](charts/niah_heatmap.png)

## Case-by-Case Ledger

| Case ID | Suite | Context | Effort | Status | Score | TTFT (s) | Reasoning Tok | Cost ($) | Notes |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `t1_niah_32K_d5_low` | tier1_niah | 32K | low | **PASS** | 1.000 | 2.10 | 46 | $0.0032 | OK |
| `t1_niah_32K_d50_low` | tier1_niah | 32K | low | **PASS** | 1.000 | 3.77 | 226 | $0.0033 | OK |
| `t1_niah_32K_d95_low` | tier1_niah | 32K | low | **PASS** | 1.000 | 3.10 | 144 | $0.0033 | OK |
| `t1_niah_128K_d5_low` | tier1_niah | 128K | low | **PASS** | 1.000 | 8.99 | 91 | $0.0129 | OK |
| `t1_niah_128K_d50_low` | tier1_niah | 128K | low | **PASS** | 1.000 | 6.16 | 143 | $0.0129 | OK |
| `t1_niah_128K_d95_low` | tier1_niah | 128K | low | **PASS** | 1.000 | 20.58 | 97 | $0.0129 | OK |
| `t1_multihop_32K_low` | tier1_multihop | 32K | low | **FAIL** | 0.000 | 2.35 | 131 | $0.0034 | Missing 0 substrings; forbidden=['Audit-Form-12A'] |
| `t1_multihop_128K_low` | tier1_multihop | 128K | low | **PASS** | 1.000 | 11.04 | 160 | $0.0130 | OK |
| `t1_agg_32K_n12_low` | tier1_aggregation | 32K | low | **PASS** | 1.000 | 4.16 | 404 | $0.0035 | OK |
| `t1_agg_128K_n12_low` | tier1_aggregation | 128K | low | **PASS** | 1.000 | 7.14 | 310 | $0.0131 | OK |
| `t1_override_32K_low` | tier1_overrides | 32K | low | **PASS** | 1.000 | 8.43 | 480 | $0.0035 | OK |
| `t1_override_128K_low` | tier1_overrides | 128K | low | **PASS** | 1.000 | 13.92 | 181 | $0.0129 | OK |
| `t1_abstain_32K_low` | tier1_abstention | 32K | low | **PASS** | 1.000 | 3.76 | 129 | $0.0033 | OK |
| `t1_abstain_128K_low` | tier1_abstention | 128K | low | **PASS** | 1.000 | 8.68 | 86 | $0.0129 | OK |
| `t2_code_bughunt_64K_low` | tier2_code | 64K | low | **FAIL** | 0.000 | 123.46 | 8192 | $0.0105 | patch_applied=False, pytest_passed=False |
| `t2_code_blastradius_64K_low` | tier2_code | 64K | low | **PASS** | 1.000 | 6.09 | 400 | $0.0067 | OK |
| `t2_code_deadflags_64K_low` | tier2_code | 64K | low | **PASS** | 1.000 | 5.30 | 442 | $0.0067 | OK |
| `t2_legal_dataroom_64K_low` | tier2_legal | 64K | low | **FAIL** | 0.825 | 47.81 | 3012 | $0.0084 | schema=True, doc_recall=1.00, field_acc=0.50, quote_acc=1.00 |
| `t2_finance_reconcile_64K_low` | tier2_finance | 64K | low | **PASS** | 1.000 | 9.72 | 826 | $0.0070 | OK |
| `t2_finance_drift_64K_low` | tier2_finance | 64K | low | **FAIL** | 0.750 | 19.12 | 1840 | $0.0077 | Missing 1 substrings; forbidden=[] |
| `t2_science_synthesis_16p_64K_low` | tier2_science | 64K | low | **FAIL** | 0.850 | 16.28 | 1344 | $0.0075 | coverage=1.00 (mid=1.00), row_acc=1.00, contra=0.50 |
| `t2_multimodal_xref_64K_low` | tier2_multimodal | 64K | low | **PASS** | 1.000 | 9.28 | 449 | $0.0068 | OK |
| `t2_agentic_toolcall_64K_low` | tier2_agentic | 64K | low | **PASS** | 1.000 | 2.84 | 55 | $0.0079 | OK |
| `t3_cache_cold_64K_low` | tier3_cache | 64K | low | **PASS** | 1.000 | 1.79 | 35 | $0.0064 | OK |
| `t3_cache_warm_64K_low` | tier3_cache | 64K | low | **PASS** | 1.000 | 1.12 | 33 | $0.0007 | OK |
