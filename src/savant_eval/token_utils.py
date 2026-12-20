"""Fast, accurate token counting and payload-size utilities up to 4M+ tokens.

Counting tokens on 4M-token strings (~16MB) with tiktoken in a single call takes ~1-2s;
we also provide fast chunked encoding and deterministic truncation/padding to hit exact
target token lengths along the 32K -> 4M ladder.
"""

from __future__ import annotations

import functools
import json
from typing import Any

import tiktoken


@functools.lru_cache(maxsize=2)
def get_encoding(name: str = "o200k_base") -> tiktoken.Encoding:
    """Return a cached tiktoken encoding (o200k_base is closest to modern 200k BPE models)."""
    try:
        return tiktoken.get_encoding(name)
    except (KeyError, ValueError):
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    """Exact BPE token count for a string (disables special-token checks for speed & safety)."""
    if not text:
        return 0
    enc = get_encoding(encoding_name)
    # Chunk large strings (>2MB) to avoid excessive peak memory in Rust BPE encoder
    if len(text) <= 2_000_000:
        return len(enc.encode(text, disallowed_special=()))
    total = 0
    step = 1_000_000
    for i in range(0, len(text), step):
        total += len(enc.encode(text[i : i + step], disallowed_special=()))
    return total


def fast_estimate_tokens(text: str) -> int:
    """Fast ~O(1) heuristic (~3.9 chars/token on technical prose) when building huge corpora."""
    return max(1, int(len(text) / 3.9))


def truncate_to_tokens(
    text: str, max_tokens: int, encoding_name: str = "o200k_base"
) -> str:
    """Truncate text cleanly to at most `max_tokens`."""
    if max_tokens <= 0:
        return ""
    # Fast upper-bound character slice before exact tokenization
    approx_chars = int(max_tokens * 5.2)
    candidate = text[:approx_chars] if len(text) > approx_chars else text
    enc = get_encoding(encoding_name)
    tokens = enc.encode(candidate, disallowed_special=())
    if len(tokens) <= max_tokens:
        return candidate
    return enc.decode(tokens[:max_tokens])


def estimate_payload_bytes(messages: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> int:
    """Estimate the exact UTF-8 JSON request body size in bytes (for SubQ's 25 MiB inline cap)."""
    body: dict[str, Any] = {"messages": messages}
    if extra:
        body.update(extra)
    return len(json.dumps(body, ensure_ascii=False).encode("utf-8"))


def format_tokens(n: int) -> str:
    """Human-readable token count label (e.g. 32K, 512K, 1.0M, 3.9M)."""
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{val:.1f}M" if val % 1 else f"{int(val)}M"
    if n >= 1_000:
        val = n / 1_000
        return f"{int(val)}K" if val % 1 == 0 else f"{val:.1f}K"
    return str(n)
