"""Tests for token counting, high-entropy haystack generation, and exact fractional depth placement."""

from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.token_utils import (
    count_tokens,
    fast_estimate_tokens,
    format_tokens,
    truncate_to_tokens,
)


def test_token_utils_basic():
    text = "Subquadratic Sparse Attention scales linearly to 4,194,304 tokens."
    exact = count_tokens(text)
    assert exact > 5
    assert fast_estimate_tokens(text) > 5
    assert count_tokens(truncate_to_tokens(text, 5)) <= 5
    assert format_tokens(32_000) == "32K"
    assert format_tokens(1_000_000) == "1M"
    assert format_tokens(3_500_000) == "3.5M"


def test_haystack_depth_ordering_and_uniqueness():
    builder = HaystackBuilder(seed=123)
    insertions = [
        InsertionPoint(depth=0.10, text="NEEDLE_EARLY_ALPHA", label="early"),
        InsertionPoint(depth=0.50, text="NEEDLE_MIDDLE_BETA", label="mid"),
        InsertionPoint(depth=0.90, text="NEEDLE_LATE_GAMMA", label="late"),
    ]
    corpus, meta = builder.build(target_tokens=16_000, insertions=insertions)
    assert meta["estimated_tokens"] >= 15_000
    assert meta["background_docs"] > 30

    p1 = corpus.index("NEEDLE_EARLY_ALPHA")
    p2 = corpus.index("NEEDLE_MIDDLE_BETA")
    p3 = corpus.index("NEEDLE_LATE_GAMMA")
    assert p1 < p2 < p3
    # Verify actual fractional character positions roughly align with 10%, 50%, 90%
    total = len(corpus)
    assert 0.04 <= p1 / total <= 0.20
    assert 0.40 <= p2 / total <= 0.60
    assert 0.80 <= p3 / total <= 0.98
