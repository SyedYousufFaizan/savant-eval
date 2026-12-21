"""Tests for token counting, RealCorpusPacker, and native AST/XBRL/arXiv ground-truth oracles."""

from pathlib import Path

import pytest

from savant_eval.corpora import (
    RealCorpusPacker,
    analyze_repo_ast,
    build_arxiv_ground_truth,
    compute_xbrl_gross_margin_delta,
    pack_whole_documents,
    query_xbrl_ground_truth,
)
from savant_eval.token_utils import (
    count_tokens,
    fast_estimate_tokens,
    format_tokens,
    truncate_to_tokens,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_token_utils_basic():
    text = "Subquadratic Sparse Attention scales linearly to 4,194,304 tokens."
    exact = count_tokens(text)
    assert exact > 5
    assert fast_estimate_tokens(text) > 5
    assert count_tokens(truncate_to_tokens(text, 5)) <= 5
    assert format_tokens(32_000) == "32K"
    assert format_tokens(1_000_000) == "1M"
    assert format_tokens(3_500_000) == "3.5M"


def test_real_corpus_packer_whole_docs_and_depth_ordering():
    st_dir = FIXTURES_DIR / "repos" / "starlette" / "starlette"
    all_files = sorted(st_dir.rglob("*.py"))
    assert len(all_files) == 5

    anchor_early = st_dir / "authentication.py"
    anchor_late = st_dir / "middleware" / "authentication.py"
    bg_files = [p for p in all_files if p not in (anchor_early, anchor_late)]

    corpus, meta = pack_whole_documents(
        files=bg_files,
        target_tokens=8_000,
        anchor_docs=[anchor_early, anchor_late],
        anchor_positions=[0.05, 0.95],
        seed=123,
        domain_hint="repos",
    )
    assert meta["zero_synthetic"] is True
    assert meta["doc_count"] >= 3
    # Both anchor files must appear completely intact and in early -> late order
    early_text = anchor_early.read_text(encoding="utf-8").strip()
    late_text = anchor_late.read_text(encoding="utf-8").strip()
    assert early_text in corpus
    assert late_text in corpus
    assert corpus.index(early_text) < corpus.index(late_text)


def test_real_corpus_packer_enforces_strict_missing_data_error(tmp_path: Path):
    # Empty data dir must raise FileNotFoundError (never silently generate synthetic filler!)
    empty_packer = RealCorpusPacker(tmp_path / "missing_data")
    with pytest.raises(FileNotFoundError, match="savant-eval fetch repos"):
        empty_packer.load_repo_documents()
    with pytest.raises(FileNotFoundError, match="savant-eval fetch sec"):
        empty_packer.load_sec_documents()

    # Requesting far more tokens than real fixture files hold must also fail loudly
    st_files = sorted((FIXTURES_DIR / "repos" / "starlette" / "starlette").rglob("*.py"))
    with pytest.raises(FileNotFoundError, match="Synthetic fallback is permanently disabled"):
        pack_whole_documents(files=st_files, target_tokens=5_000_000, domain_hint="repos")


def test_analyze_repo_ast_offline_fixtures():
    st_root = FIXTURES_DIR / "repos" / "starlette"
    idx = analyze_repo_ast(st_root)
    assert len(idx.files_analyzed) == 5
    # Verify real cross-file 4-hop chain discovered strictly from the 5 checked-in Starlette files
    chains = idx.find_multihop_chains(min_hops=4, max_chains=3)
    assert len(chains) >= 1
    syms = [h["symbol"] for h in chains[0].hops]
    assert syms == ["Address", "HTTPConnection", "AuthenticationBackend", "AuthenticationMiddleware"]


def test_xbrl_and_arxiv_oracles_offline_fixtures():
    nvda_rev = query_xbrl_ground_truth(FIXTURES_DIR, "NVDA", "revenue", form="10-K", limit=4)
    assert len(nvda_rev) >= 2
    assert nvda_rev[-1].val > 100_000_000_000

    msft_gm = compute_xbrl_gross_margin_delta(FIXTURES_DIR, "MSFT")
    assert 50.0 < msft_gm["curr_gross_margin_pct"] < 90.0
    assert isinstance(msft_gm["delta_pp"], float)

    arx_rows = build_arxiv_ground_truth(FIXTURES_DIR)
    assert len(arx_rows) == 2
    ids = {r["arxiv_id"] for r in arx_rows}
    assert {"2601.15305v1", "2307.13365v3"} == ids
