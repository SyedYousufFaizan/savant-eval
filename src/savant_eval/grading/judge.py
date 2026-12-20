"""Optional Pairwise Blind LLM-as-a-Judge for open-ended synthesis comparisons.

Uses a *different* model family (e.g., Anthropic or OpenAI) with anonymized outputs
(Model A vs Model B, randomized order) on a strict 0-3 rubric so there is zero self-bias.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from savant_eval.grading.deterministic import extract_json_payload


@dataclass
class PairwiseVerdict:
    winner: str  # "candidate" | "baseline" | "tie"
    candidate_score: int  # 0..3
    baseline_score: int  # 0..3
    rationale: str
    order_swapped: bool


_JUDGE_SYSTEM = """You are an impartial, strict technical evaluator comparing two anonymized model outputs (Model A and Model B) on a long-context synthesis task.
Score each model independently from 0 to 3:
  0 = Incorrect, fabricated, or misses core facts
  1 = Partial recall with major omissions or unsupported claims
  2 = Accurate and grounded with minor omissions
  3 = Comprehensive, exact, well-cited, zero hallucinations

Respond strictly as JSON:
{"score_a": 0..3, "score_b": 0..3, "winner": "A"|"B"|"TIE", "rationale": "brief justification"}
"""


class PairwiseBlindJudge:
    """Calls an external OpenAI-compatible judge model with randomized A/B blinding."""

    def __init__(
        self,
        model: str = "gpt-4.1",
        api_key: str | None = None,
        base_url: str | None = None,
        seed: int = 42,
    ) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required to run PairwiseBlindJudge.")
        self.model = model
        self._rng = random.Random(seed)
        self.client = OpenAI(api_key=key, base_url=base_url)

    def compare(
        self,
        task_prompt: str,
        reference_notes: str,
        candidate_output: str,
        baseline_output: str,
    ) -> PairwiseVerdict:
        swap = self._rng.random() < 0.5
        out_a, out_b = (baseline_output, candidate_output) if swap else (candidate_output, baseline_output)

        user_msg = (
            f"TASK:\n{task_prompt}\n\n"
            f"REFERENCE GROUND-TRUTH NOTES:\n{reference_notes}\n\n"
            f"=== MODEL A ===\n{out_a}\n\n"
            f"=== MODEL B ===\n{out_b}\n"
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        parsed: dict[str, Any] = extract_json_payload(content) or {}
        score_a = int(parsed.get("score_a", 0))
        score_b = int(parsed.get("score_b", 0))
        raw_winner = str(parsed.get("winner", "TIE")).upper()
        rationale = str(parsed.get("rationale", content[:300]))

        if swap:
            cand_score, base_score = score_b, score_a
            winner = "candidate" if raw_winner == "B" else ("baseline" if raw_winner == "A" else "tie")
        else:
            cand_score, base_score = score_a, score_b
            winner = "candidate" if raw_winner == "A" else ("baseline" if raw_winner == "B" else "tie")

        return PairwiseVerdict(
            winner=winner,
            candidate_score=cand_score,
            baseline_score=base_score,
            rationale=rationale,
            order_swapped=swap,
        )
