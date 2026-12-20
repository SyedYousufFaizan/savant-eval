"""Base suite protocol and suite registry."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from savant_eval.config import EvalCase, RunConfig


class SuiteBuilder(Protocol):
    """Callable that lazily yields EvalCases (lazy so 4M-token strings are built one at a time!)."""

    def __call__(self, config: RunConfig) -> Iterator[EvalCase]: ...
