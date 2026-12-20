"""Corpus generation, real-world dataset fetchers, and multimodal asset builders."""

from savant_eval.corpora.fetchers import (
    fetch_arxiv_papers,
    fetch_oss_repos,
    fetch_sec_filings,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.corpora.multimodal import (
    ChartSpec,
    generate_financial_summary_pdf,
    generate_telemetry_chart,
)

__all__ = [
    "ChartSpec",
    "HaystackBuilder",
    "InsertionPoint",
    "fetch_arxiv_papers",
    "fetch_oss_repos",
    "fetch_sec_filings",
    "generate_financial_summary_pdf",
    "generate_telemetry_chart",
]
