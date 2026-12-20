"""Pluggable provider interface for Savant-Eval (SubQ Savant 1.4, Mock, and future baselines)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from savant_eval.config import EvalCase, RunConfig, UsageMetrics


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token pricing in USD."""

    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float

    def compute_cost(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> tuple[float, float, float, float]:
        uncached_input = max(0, prompt_tokens - cached_tokens)
        input_cost = (uncached_input / 1_000_000) * self.input_per_1m
        cached_cost = (cached_tokens / 1_000_000) * self.cached_input_per_1m
        output_cost = (completion_tokens / 1_000_000) * self.output_per_1m
        total = input_cost + cached_cost + output_cost
        return (
            round(input_cost, 6),
            round(cached_cost, 6),
            round(output_cost, 6),
            round(total, 6),
        )


# Official SubQ Savant 1.4 pricing ($0.10/1M input, $0.01/1M cached input, $0.50/1M output)
SUBQ_SAVANT_14_PRICING = ModelPricing(
    input_per_1m=0.10,
    cached_input_per_1m=0.01,
    output_per_1m=0.50,
)


@dataclass
class ProviderResponse:
    """Normalized model response returned by any provider."""

    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: UsageMetrics = field(default_factory=UsageMetrics)
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    """Abstract base class for model providers (SubQ, Mock, future Claude/Gemini/RAG baselines)."""

    name: str
    model: str
    pricing: ModelPricing

    @abstractmethod
    def complete(self, case: EvalCase) -> ProviderResponse:
        """Execute a single EvalCase and return normalized text, tool calls, and usage metrics."""

    def ping(self) -> dict[str, Any]:
        """Run a minimal live health/capability check against the provider."""
        raise NotImplementedError


def create_provider(config: RunConfig) -> BaseProvider:
    """Instantiate a provider from RunConfig."""
    if config.provider == "mock":
        from savant_eval.providers.mock import MockProvider

        return MockProvider(model=config.model, seed=config.seed)
    if config.provider == "subq":
        from savant_eval.providers.subq import SubQProvider

        return SubQProvider(
            model=config.model,
            api_mode=config.api_mode,
            tpm_input_limit=config.tpm_input_limit,
            inline_payload_limit_bytes=config.inline_payload_limit_bytes,
        )
    raise ValueError(f"Unsupported provider: {config.provider}")
