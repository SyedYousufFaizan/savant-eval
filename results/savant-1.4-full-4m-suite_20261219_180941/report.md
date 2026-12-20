# SubQ Savant 1.4 — 4M Context Evaluation Report

- **Scorecard Total:** `91.27 / 100` (`91.3%`)
- **Completed Cases:** `70 / 70` (Pass Rate: `98.6%`)
- **Total Spend:** `$9.2450` | **Cost / Correct:** `$0.1340`
- **Prompt Tokens:** `94,057,942` (Cached: `2,002,048`)
- **Reasoning Token Share:** `75.2%` of completion tokens

## 100-Point Scorecard

| Category | Weight | Earned | Score | Cases Passed | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Effective Context & Sparse Stress Tests | 30 | 30.00 | 100.0% | 50/50 | 50/50 passed (avg score 100.0%) |
| Real-World Domain Accuracy | 30 | 27.31 | 91.0% | 7/8 | 7/8 passed (avg score 91.0%) |
| Calibration & Honesty | 15 | 15.00 | 100.0% | 6/6 | Avg hallucination rate=0.0%, verbatim citation acc=100.0% |
| Instruction & Tool/JSON Adherence | 10 | 10.00 | 100.0% | 1/1 | 1/1 passed (avg score 100.0%) |
| Efficiency & Economics | 15 | 8.96 | 59.8% | 5/5 | Cost/correct=$0.134, cache_hit=33%, TTFT/1M=33.39s |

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
| `t1_niah_32K_d5_high` | tier1_niah | 32K | high | **PASS** | 1.000 | 2.91 | 64 | $0.0033 | OK |
| `t1_niah_32K_d25_high` | tier1_niah | 32K | high | **PASS** | 1.000 | 4.76 | 138 | $0.0033 | OK |
| `t1_niah_32K_d50_high` | tier1_niah | 32K | high | **PASS** | 1.000 | 5.27 | 139 | $0.0033 | OK |
| `t1_niah_32K_d75_high` | tier1_niah | 32K | high | **PASS** | 1.000 | 3.32 | 142 | $0.0033 | OK |
| `t1_niah_32K_d95_high` | tier1_niah | 32K | high | **PASS** | 1.000 | 2.80 | 87 | $0.0033 | OK |
| `t1_niah_128K_d5_high` | tier1_niah | 128K | high | **PASS** | 1.000 | 5.29 | 156 | $0.0129 | OK |
| `t1_niah_128K_d25_high` | tier1_niah | 128K | high | **PASS** | 1.000 | 5.40 | 133 | $0.0129 | OK |
| `t1_niah_128K_d50_high` | tier1_niah | 128K | high | **PASS** | 1.000 | 10.03 | 128 | $0.0129 | OK |
| `t1_niah_128K_d75_high` | tier1_niah | 128K | high | **PASS** | 1.000 | 6.12 | 137 | $0.0129 | OK |
| `t1_niah_128K_d95_high` | tier1_niah | 128K | high | **PASS** | 1.000 | 14.23 | 167 | $0.0129 | OK |
| `t1_niah_512K_d5_high` | tier1_niah | 512K | high | **PASS** | 1.000 | 10.90 | 109 | $0.0513 | OK |
| `t1_niah_512K_d25_high` | tier1_niah | 512K | high | **PASS** | 1.000 | 16.98 | 74 | $0.0513 | OK |
| `t1_niah_512K_d50_high` | tier1_niah | 512K | high | **PASS** | 1.000 | 15.85 | 120 | $0.0513 | OK |
| `t1_niah_512K_d75_high` | tier1_niah | 512K | high | **PASS** | 1.000 | 21.83 | 140 | $0.0513 | OK |
| `t1_niah_512K_d95_high` | tier1_niah | 512K | high | **PASS** | 1.000 | 22.91 | 164 | $0.0513 | OK |
| `t1_niah_1M_d5_high` | tier1_niah | 1M | high | **PASS** | 1.000 | 37.48 | 151 | $0.1002 | OK |
| `t1_niah_1M_d25_high` | tier1_niah | 1M | high | **PASS** | 1.000 | 24.60 | 151 | $0.1002 | OK |
| `t1_niah_1M_d50_high` | tier1_niah | 1M | high | **PASS** | 1.000 | 36.25 | 175 | $0.1002 | OK |
| `t1_niah_1M_d75_high` | tier1_niah | 1M | high | **PASS** | 1.000 | 38.80 | 29 | $0.1002 | OK |
| `t1_niah_1M_d95_high` | tier1_niah | 1M | high | **PASS** | 1.000 | 47.93 | 161 | $0.1002 | OK |
| `t1_niah_2M_d5_high` | tier1_niah | 2M | high | **PASS** | 1.000 | 45.05 | 127 | $0.2003 | OK |
| `t1_niah_2M_d25_high` | tier1_niah | 2M | high | **PASS** | 1.000 | 41.63 | 96 | $0.2002 | OK |
| `t1_niah_2M_d50_high` | tier1_niah | 2M | high | **PASS** | 1.000 | 55.48 | 132 | $0.2003 | OK |
| `t1_niah_2M_d75_high` | tier1_niah | 2M | high | **PASS** | 1.000 | 58.44 | 153 | $0.2003 | OK |
| `t1_niah_2M_d95_high` | tier1_niah | 2M | high | **PASS** | 1.000 | 49.45 | 175 | $0.2003 | OK |
| `t1_niah_3.5M_d5_high` | tier1_niah | 3.5M | high | **PASS** | 1.000 | 96.63 | 128 | $0.3503 | OK |
| `t1_niah_3.5M_d25_high` | tier1_niah | 3.5M | high | **PASS** | 1.000 | 101.65 | 168 | $0.3503 | OK |
| `t1_niah_3.5M_d50_high` | tier1_niah | 3.5M | high | **PASS** | 1.000 | 84.75 | 181 | $0.3503 | OK |
| `t1_niah_3.5M_d75_high` | tier1_niah | 3.5M | high | **PASS** | 1.000 | 74.41 | 122 | $0.3503 | OK |
| `t1_niah_3.5M_d95_high` | tier1_niah | 3.5M | high | **PASS** | 1.000 | 85.29 | 166 | $0.3504 | OK |
| `t1_multihop_32K_high` | tier1_multihop | 32K | high | **PASS** | 1.000 | 2.90 | 143 | $0.0033 | OK |
| `t1_multihop_128K_high` | tier1_multihop | 128K | high | **PASS** | 1.000 | 12.23 | 136 | $0.0129 | OK |
| `t1_multihop_512K_high` | tier1_multihop | 512K | high | **PASS** | 1.000 | 10.43 | 131 | $0.0514 | OK |
| `t1_multihop_1M_high` | tier1_multihop | 1M | high | **PASS** | 1.000 | 24.30 | 89 | $0.1002 | OK |
| `t1_multihop_2M_high` | tier1_multihop | 2M | high | **PASS** | 1.000 | 38.90 | 130 | $0.2003 | OK |
| `t1_multihop_3.5M_high` | tier1_multihop | 3.5M | high | **PASS** | 1.000 | 110.16 | 184 | $0.3503 | OK |
| `t1_agg_32K_n30_high` | tier1_aggregation | 32K | high | **PASS** | 1.000 | 5.99 | 444 | $0.0036 | OK |
| `t1_agg_128K_n30_high` | tier1_aggregation | 128K | high | **PASS** | 1.000 | 7.66 | 614 | $0.0133 | OK |
| `t1_agg_512K_n30_high` | tier1_aggregation | 512K | high | **PASS** | 1.000 | 18.01 | 881 | $0.0519 | OK |
| `t1_agg_1M_n30_high` | tier1_aggregation | 1M | high | **PASS** | 1.000 | 52.70 | 790 | $0.1006 | OK |
| `t1_agg_2M_n30_high` | tier1_aggregation | 2M | high | **PASS** | 1.000 | 212.61 | 1371 | $0.2010 | OK |
| `t1_agg_3.5M_n30_high` | tier1_aggregation | 3.5M | high | **PASS** | 1.000 | 142.27 | 986 | $0.3508 | OK |
| `t1_override_32K_high` | tier1_overrides | 32K | high | **PASS** | 1.000 | 4.50 | 176 | $0.0033 | OK |
| `t1_override_128K_high` | tier1_overrides | 128K | high | **PASS** | 1.000 | 5.02 | 290 | $0.0130 | OK |
| `t1_override_512K_high` | tier1_overrides | 512K | high | **PASS** | 1.000 | 16.69 | 262 | $0.0514 | OK |
| `t1_override_1M_high` | tier1_overrides | 1M | high | **PASS** | 1.000 | 45.33 | 168 | $0.1002 | OK |
| `t1_override_2M_high` | tier1_overrides | 2M | high | **PASS** | 1.000 | 62.70 | 275 | $0.2003 | OK |
| `t1_override_3.5M_high` | tier1_overrides | 3.5M | high | **PASS** | 1.000 | 86.59 | 279 | $0.3504 | OK |
| `t1_abstain_32K_high` | tier1_abstention | 32K | high | **PASS** | 1.000 | 6.89 | 294 | $0.0034 | OK |
| `t1_abstain_128K_high` | tier1_abstention | 128K | high | **PASS** | 1.000 | 6.96 | 232 | $0.0130 | OK |
| `t1_abstain_512K_high` | tier1_abstention | 512K | high | **PASS** | 1.000 | 12.23 | 178 | $0.0514 | OK |
| `t1_abstain_1M_high` | tier1_abstention | 1M | high | **PASS** | 1.000 | 21.63 | 252 | $0.1003 | OK |
| `t1_abstain_2M_high` | tier1_abstention | 2M | high | **PASS** | 1.000 | 65.73 | 279 | $0.2004 | OK |
| `t1_abstain_3.5M_high` | tier1_abstention | 3.5M | high | **PASS** | 1.000 | 107.43 | 356 | $0.3504 | OK |
| `t2_code_bughunt_1.5M_high` | tier2_code | 1.5M | high | **FAIL** | 0.350 | 72.31 | 4293 | $0.1530 | patch_applied=False, pytest_passed=False |
| `t2_code_blastradius_1.5M_high` | tier2_code | 1.5M | high | **PASS** | 1.000 | 45.23 | 488 | $0.1505 | OK |
| `t2_code_deadflags_1.5M_high` | tier2_code | 1.5M | high | **PASS** | 1.000 | 46.77 | 388 | $0.1504 | OK |
| `t2_legal_dataroom_2M_high` | tier2_legal | 2M | high | **PASS** | 0.934 | 137.33 | 4517 | $0.2029 | OK |
| `t2_finance_reconcile_2M_high` | tier2_finance | 2M | high | **PASS** | 1.000 | 67.91 | 987 | $0.2009 | OK |
| `t2_finance_drift_2M_high` | tier2_finance | 2M | high | **PASS** | 1.000 | 63.60 | 1739 | $0.2015 | OK |
| `t2_science_synthesis_40p_1.5M_high` | tier2_science | 1.5M | high | **PASS** | 1.000 | 67.49 | 2577 | $0.1530 | OK |
| `t2_multimodal_xref_1.5M_high` | tier2_multimodal | 1.5M | high | **PASS** | 1.000 | 48.24 | 449 | $0.1506 | OK |
| `t2_agentic_toolcall_1.5M_high` | tier2_agentic | 1.5M | high | **PASS** | 1.000 | 39.87 | 65 | $0.1516 | OK |
| `t3_cache_cold_2M_high` | tier3_cache | 2M | high | **PASS** | 1.000 | 45.13 | 100 | $0.2003 | OK |
| `t3_cache_warm_2M_high` | tier3_cache | 2M | high | **PASS** | 1.000 | 8.72 | 62 | $0.0201 | OK |
| `t3_effort_low_1M` | tier3_effort_sweep | 1M | low | **PASS** | 1.000 | 20.81 | 79 | $0.1002 | OK |
| `t3_effort_high_1M` | tier3_effort_sweep | 1M | high | **PASS** | 1.000 | 21.43 | 78 | $0.1002 | OK |
| `t3_effort_max_1M` | tier3_effort_sweep | 1M | max | **PASS** | 1.000 | 20.64 | 145 | $0.1002 | OK |
| `t3_ceiling_3.5M_high` | tier3_ceiling | 3.5M | high | **PASS** | 1.000 | 75.03 | 164 | $0.3503 | OK |
| `t3_ceiling_3.9M_high` | tier3_ceiling | 3.9M | high | **PASS** | 1.000 | 98.27 | 102 | $0.3903 | OK |
