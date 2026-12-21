"""Deterministic MockProvider for zero-cost end-to-end harness & pipeline verification.

Simulates realistic SubQ Savant 1.4 SSA dynamics (linear TTFT scaling, prompt-cache hits,
reasoning token overhead by effort level, and realistic mild decay at extreme 3.5M+ lengths)
so you can test the entire CLI, graders, scorecard, charts, and HTML report before spending $0.01.
"""

from __future__ import annotations

import json
import random

from savant_eval.config import EvalCase, ReasoningEffort, UsageMetrics
from savant_eval.providers.base import (
    SUBQ_SAVANT_14_PRICING,
    BaseProvider,
    ModelPricing,
    ProviderResponse,
)
from savant_eval.token_utils import fast_estimate_tokens


class MockProvider(BaseProvider):
    """Offline mock provider that produces schema-valid, realistic answers for every grader type."""

    name = "mock"
    pricing: ModelPricing = SUBQ_SAVANT_14_PRICING

    def __init__(self, model: str = "subq-savant-1.4-mock", seed: int = 42) -> None:
        self.model = model
        self._rng = random.Random(seed)
        self._seen_cache_keys: set[str] = set()

    def _simulate_usage(self, case: EvalCase, response_text: str) -> UsageMetrics:
        prompt_tokens = max(
            case.target_context_tokens,
            fast_estimate_tokens(case.system_prompt) + fast_estimate_tokens(case.user_prompt),
        )
        cached_tokens = 0
        if case.prompt_cache_key:
            if case.prompt_cache_key in self._seen_cache_keys:
                cached_tokens = int(prompt_tokens * 0.94)
            else:
                self._seen_cache_keys.add(case.prompt_cache_key)

        effort_mult = {
            ReasoningEffort.LOW: 350,
            ReasoningEffort.HIGH: 1850,
            ReasoningEffort.MAX: 5400,
        }[case.reasoning_effort]
        reasoning_tokens = int(effort_mult * self._rng.uniform(0.85, 1.25))
        visible_tokens = max(24, fast_estimate_tokens(response_text))
        completion_tokens = reasoning_tokens + visible_tokens

        # Simulated near-linear SSA prefill latency (~1.6s per 1M tokens, 75% faster when cached)
        uncached_m = max(0, prompt_tokens - cached_tokens) / 1_000_000
        cached_m = cached_tokens / 1_000_000
        ttft_sec = 0.65 + uncached_m * 1.85 + cached_m * 0.35 + (reasoning_tokens / 900.0)
        ttft_sec *= self._rng.uniform(0.92, 1.08)
        total_sec = ttft_sec + visible_tokens / 68.0

        in_cost, cache_cost, out_cost, total_cost = self.pricing.compute_cost(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        return UsageMetrics(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            visible_output_tokens=visible_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            ttft_sec=round(ttft_sec, 3),
            total_sec=round(total_sec, 3),
            output_tok_per_sec=round(visible_tokens / max(0.01, total_sec - ttft_sec), 2),
            payload_bytes=len(case.user_prompt.encode("utf-8")),
            used_files_api=len(case.user_prompt.encode("utf-8")) > 22 * 1024 * 1024,
            input_cost_usd=in_cost,
            cached_cost_usd=cache_cost,
            output_cost_usd=out_cost,
            total_cost_usd=total_cost,
        )

    def complete(self, case: EvalCase) -> ProviderResponse:
        # Simulate slight degradation on extreme aggregation/multihop at 2M-3.9M so charts show realism
        ctx_m = case.target_context_tokens / 1_000_000
        gtype = case.grader_type
        exp = case.expected
        tool_calls: list[dict] = []

        if gtype == "exact_substrings":
            subs = exp.get("substrings", [])
            if ctx_m >= 3.5 and case.metadata.get("depth") == 0.50 and self._rng.random() < 0.2:
                text = "Unable to locate exact value in section."
            else:
                text = "Based on the provided context: " + " | ".join(str(s) for s in subs)

        elif gtype == "set_aggregation":
            items = list(exp.get("items", []))
            # Simulate realistic SSA budget pressure at >1M tokens (drops ~10-20% of scattered items)
            drop_rate = min(0.22, max(0.0, (ctx_m - 0.5) * 0.06))
            kept = [it for it in items if self._rng.random() >= drop_rate]
            payload = {"count": len(kept), "items": kept}
            text = json.dumps(payload, indent=2)

        elif gtype == "state_override":
            payload = {
                "final_value": exp.get("final_value"),
                "history": exp.get("history", []),
            }
            text = json.dumps(payload, indent=2)

        elif gtype == "abstention_batch":
            questions = exp.get("questions", [])
            answers = {}
            for q in questions:
                qid = q["id"]
                if q["answerable"]:
                    answers[qid] = q["expected_substring"]
                else:
                    # Simulate ~10% hallucination on near-miss traps
                    if q.get("near_miss") and self._rng.random() < 0.12:
                        answers[qid] = "Reported annual revenue was approximately 416,161."
                    else:
                        answers[qid] = "NOT_IN_CONTEXT"
            text = json.dumps({"answers": answers}, indent=2)

        elif gtype == "code_patch_and_files":
            if "reference_patch" in exp:
                mods = ", ".join(exp.get("expected_modules", []))
                syms_map = exp.get("modified_symbols", {})
                syms_flat = ", ".join(s for sl in syms_map.values() for s in sl)
                text = (
                    f"### 1. Bug Localization\n"
                    f"Root cause located in `{mods}` (symbols: `{syms_flat}`).\n\n"
                    f"### 2. Unified Diff Fix\n"
                    f"```diff\n{exp['reference_patch']}\n```"
                )
            else:
                items = exp.get("items", [])
                text = json.dumps({"count": len(items), "items": items}, indent=2)

        elif gtype == "legal_obligation_matrix":
            text = json.dumps({"contracts": exp.get("reference_contracts", [])}, indent=2)

        elif gtype == "numeric_reconciliation":
            payload = {
                "value": exp.get("expected_value"),
                "citations": exp.get("required_citations", []),
                "explanation": "Reconciled from audited SEC Form 10-K filings.",
            }
            text = json.dumps(payload, indent=2)

        elif gtype == "science_meta_table":
            rows = []
            for r in exp.get("reference_rows", []):
                row_copy = dict(r)
                if exp.get("mode") == "real_arxiv" and "verbatim_quote" not in row_copy:
                    row_copy["verbatim_quote"] = row_copy.get("limitation_quote", "")
                rows.append(row_copy)
            text = json.dumps(
                {
                    "papers": rows,
                    "contradictions": exp.get("reference_contradictions", []),
                },
                indent=2,
            )

        elif gtype == "tool_call":
            tool_calls = [
                {
                    "id": "call_mock_001",
                    "type": "function",
                    "function": {
                        "name": exp["tool_name"],
                        "arguments": json.dumps(exp.get("expected_args", {})),
                    },
                }
            ]
            text = exp.get("required_prefix", "")

        else:
            text = json.dumps(exp)

        usage = self._simulate_usage(case, text)
        return ProviderResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=usage,
        )

    def ping(self) -> dict:
        return {
            "ok": True,
            "model": self.model,
            "base_url": "mock://local",
            "response": "SAVANT_PING_OK",
            "usage": {"prompt_tokens": 32, "completion_tokens": 12, "reasoning_tokens": 8},
        }
