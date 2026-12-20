"""Core configuration, task, result, and scorecard schemas for savant-eval."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ReasoningEffort(str, Enum):
    """SubQ Savant 1.4 strictly supports low, high, max (never 'none')."""

    LOW = "low"
    HIGH = "high"
    MAX = "max"


class Tier(str, Enum):
    TIER1_SSA = "tier1_ssa"
    TIER2_CODE = "tier2_code"
    TIER2_LEGAL = "tier2_legal"
    TIER2_FINANCE = "tier2_finance"
    TIER2_SCIENCE = "tier2_science"
    TIER2_MULTIMODAL = "tier2_multimodal"
    TIER2_AGENTIC = "tier2_agentic"
    TIER3_SYSTEMS = "tier3_systems"


class ScorecardBucket(str, Enum):
    """The 5 weighted categories in the 100-point scorecard."""

    EFFECTIVE_CONTEXT_SSA = "effective_context_ssa"  # 30 pts
    REAL_WORLD_DOMAIN = "real_world_domain"  # 30 pts
    CALIBRATION_HONESTY = "calibration_honesty"  # 15 pts
    INSTRUCTION_TOOL_JSON = "instruction_tool_json"  # 10 pts
    EFFICIENCY_ECONOMICS = "efficiency_economics"  # 15 pts


SCORECARD_WEIGHTS: dict[ScorecardBucket, float] = {
    ScorecardBucket.EFFECTIVE_CONTEXT_SSA: 30.0,
    ScorecardBucket.REAL_WORLD_DOMAIN: 30.0,
    ScorecardBucket.CALIBRATION_HONESTY: 15.0,
    ScorecardBucket.INSTRUCTION_TOOL_JSON: 10.0,
    ScorecardBucket.EFFICIENCY_ECONOMICS: 15.0,
}

# Canonical context ladder (tokens). Savant 1.4 ceiling is 4,194,304 shared in+out.
DEFAULT_CONTEXT_LADDER: list[int] = [
    32_000,
    128_000,
    512_000,
    1_000_000,
    2_000_000,
    3_500_000,
]

MAX_SAVANT_CONTEXT_TOKENS = 4_194_304


class Attachment(BaseModel):
    """Binary or file attachment (image PNG/JPEG/WebP, PDF, or text file)."""

    kind: Literal["image", "pdf", "file"]
    path: Path
    mime_type: str
    label: str = ""
    prefer_files_api: bool = False


class EvalCase(BaseModel):
    """Single executable evaluation case sent to a model provider."""

    case_id: str
    suite: str
    tier: Tier
    bucket: ScorecardBucket
    title: str
    target_context_tokens: int
    reasoning_effort: ReasoningEffort = ReasoningEffort.HIGH
    max_tokens: int = 16_384

    system_prompt: str
    user_prompt: str
    attachments: list[Attachment] = Field(default_factory=list)

    # Tool calling OR structured output (never both simultaneously on Savant 1.4!)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Literal["auto", "none"] | None = None
    response_format: dict[str, Any] | None = None

    # Prompt caching key (sent as prompt_cache_key / x-session-id)
    prompt_cache_key: str | None = None
    cache_phase: Literal["none", "cold", "warm"] = "none"

    # Ground-truth grading specification & extra metadata (depth, hop count, etc.)
    grader_type: str
    expected: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("response_format")
    @classmethod
    def _forbid_tools_with_structured_output(
        cls, v: dict[str, Any] | None, info: Any
    ) -> dict[str, Any] | None:
        if v is not None and info.data.get("tools"):
            raise ValueError(
                "SubQ Savant 1.4 must not combine `tools` and `response_format` in the same call."
            )
        return v


class UsageMetrics(BaseModel):
    """Token accounting, latency, and cost metrics for one API call."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    visible_output_tokens: int = 0
    total_tokens: int = 0

    ttft_sec: float = 0.0
    total_sec: float = 0.0
    output_tok_per_sec: float = 0.0
    payload_bytes: int = 0
    used_files_api: bool = False

    input_cost_usd: float = 0.0
    cached_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class GradeResult(BaseModel):
    """Deterministic or judge-based grading output for one case."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    hallucination_rate: float | None = None
    citation_accuracy: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    failure_reason: str | None = None


class EvalResult(BaseModel):
    """Complete serialized record written as one line of the run JSONL ledger."""

    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    provider: str
    model: str

    case_id: str
    suite: str
    tier: Tier
    bucket: ScorecardBucket
    title: str
    target_context_tokens: int
    reasoning_effort: ReasoningEffort
    cache_phase: Literal["none", "cold", "warm"] = "none"

    status: Literal["ok", "error", "skipped"] = "ok"
    error_message: str | None = None

    raw_response: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str | None = None

    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    grade: GradeResult = Field(
        default_factory=lambda: GradeResult(passed=False, score=0.0)
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Top-level configuration loaded from YAML or CLI flags."""

    name: str = "savant-1.4-eval"
    provider: Literal["subq", "mock"] = "subq"
    model: str = "subq-savant-1.4"
    api_mode: Literal["chat_completions", "responses"] = "chat_completions"

    # Context ladder & efforts for Tier 1 + Tier 3
    context_ladder: list[int] = Field(default_factory=lambda: list(DEFAULT_CONTEXT_LADDER))
    efforts: list[ReasoningEffort] = Field(
        default_factory=lambda: [ReasoningEffort.HIGH]
    )
    tier1_depths: list[float] = Field(default_factory=lambda: [0.05, 0.25, 0.50, 0.75, 0.95])
    tier1_aggregation_count: int = 30
    tier1_override_steps: int = 7
    tier1_abstention_questions: int = 10

    # Which suites to run
    suites: list[str] = Field(
        default_factory=lambda: [
            "tier1_niah",
            "tier1_multihop",
            "tier1_aggregation",
            "tier1_overrides",
            "tier1_abstention",
            "tier2_code",
            "tier2_legal",
            "tier2_finance",
            "tier2_science",
            "tier2_multimodal",
            "tier2_agentic",
            "tier3_cache",
            "tier3_effort_sweep",
            "tier3_ceiling",
        ]
    )

    # Tier 2 target context lengths (tokens) — tuned for realistic 4M stress
    tier2_code_tokens: int = 1_500_000
    tier2_legal_tokens: int = 2_000_000
    tier2_finance_tokens: int = 2_000_000
    tier2_science_tokens: int = 1_500_000
    tier2_multimodal_tokens: int = 1_500_000
    tier2_agentic_tokens: int = 1_500_000
    tier3_cache_tokens: int = 2_000_000
    tier3_ceiling_tokens: list[int] = Field(
        default_factory=lambda: [3_500_000, 3_900_000]
    )

    # Operational safety & budget limits
    max_budget_usd: float = 25.0
    max_tokens: int = 16_384
    tpm_input_limit: int = 4_800_000  # SubQ org default is 5M input TPM; leave 200K safety buffer
    inline_payload_limit_bytes: int = 22 * 1024 * 1024  # SubQ inline cap is 25 MiB
    seed: int = 42

    data_dir: Path = Path("data")
    results_dir: Path = Path("results")

    @classmethod
    def from_yaml(cls, path: Path) -> RunConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
