"""Automated real-world corpus fetchers for Tier 2 benchmarks (cached under data/).

Supports:
- Open-source repositories via shallow git clone (FastAPI, Starlette, Pydantic, etc.)
- SEC EDGAR 10-K / 10-Q filings via official data.sec.gov JSON API
- arXiv open-access scientific papers (metadata + optional PDF text extraction)
- Public contracts / SEC Exhibit-10 material agreements
"""

from __future__ import annotations

import os
import re
import subprocess
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path
from typing import Any

import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

DEFAULT_REPOS: dict[str, str] = {
    "fastapi": "https://github.com/fastapi/fastapi.git",
    "starlette": "https://github.com/encode/starlette.git",
    "pydantic": "https://github.com/pydantic/pydantic.git",
}

# Well-known public company CIKs for SEC EDGAR 10-K/10-Q fetching
DEFAULT_SEC_CIKS: dict[str, str] = {
    "NVDA": "0001045810",
    "AMD": "0000002488",
    "MSFT": "0000789019",
}

_SOURCE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".yaml", ".yml", ".toml", ".md", ".json"
}


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_oss_repos(
    data_dir: Path,
    repos: dict[str, str] | None = None,
    max_file_bytes: int = 250_000,
) -> dict[str, Path]:
    """Shallow-clone open-source repos and build flattened file-delimited text bundles."""
    target_repos = repos or DEFAULT_REPOS
    repos_root = data_dir / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)
    bundles: dict[str, Path] = {}

    for name, url in target_repos.items():
        repo_path = repos_root / name
        if not repo_path.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(repo_path)],
                check=True,
                capture_output=True,
            )

        bundle_path = repos_root / f"{name}_flattened.txt"
        parts: list[str] = []
        for file_path in sorted(repo_path.rglob("*")):
            if not file_path.is_file():
                continue
            if any(part.startswith(".") or part in ("node_modules", "__pycache__") for part in file_path.parts):
                continue
            if file_path.suffix.lower() not in _SOURCE_EXTENSIONS:
                continue
            if file_path.stat().st_size > max_file_bytes:
                continue
            rel = file_path.relative_to(repo_path)
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            parts.append(f"=== FILE: {name}/{rel} ===\n{content}\n\n")

        bundle_path.write_text("".join(parts), encoding="utf-8")
        bundles[name] = bundle_path

    return bundles


def fetch_sec_filings(
    data_dir: Path,
    ciks: dict[str, str] | None = None,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
    max_filings_per_company: int = 6,
) -> list[Path]:
    """Download public SEC EDGAR filings (10-K/10-Q) into `data/sec/` as clean text files."""
    user_agent = os.environ.get("SEC_USER_AGENT", "SavantEvalResearch contact@example.com")
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    sec_dir = data_dir / "sec"
    sec_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    targets = ciks or DEFAULT_SEC_CIKS
    with httpx.Client(headers=headers, timeout=45.0, follow_redirects=True) as client:
        for ticker, cik in targets.items():
            cik_padded = cik.zfill(10)
            cik_int = str(int(cik))
            sub_url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
            resp = client.get(sub_url)
            resp.raise_for_status()
            recent = resp.json().get("filings", {}).get("recent", {})

            form_list = recent.get("form", [])
            acc_list = recent.get("accessionNumber", [])
            doc_list = recent.get("primaryDocument", [])
            date_list = recent.get("filingDate", [])

            count = 0
            for form, acc, doc, fdate in zip(form_list, acc_list, doc_list, date_list):
                if form not in forms:
                    continue
                out_path = sec_dir / f"{ticker}_{form}_{fdate}.txt"
                if out_path.exists():
                    saved.append(out_path)
                    count += 1
                    if count >= max_filings_per_company:
                        break
                    continue

                acc_clean = acc.replace("-", "")
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}"
                doc_resp = client.get(doc_url)
                if doc_resp.status_code != 200:
                    continue
                cleaned = _strip_html(doc_resp.text)
                header = f"=== SEC FILING: {ticker} | {form} | FILED {fdate} | ACC {acc} ===\n\n"
                out_path.write_text(header + cleaned, encoding="utf-8")
                saved.append(out_path)
                count += 1
                if count >= max_filings_per_company:
                    break
    return saved


def fetch_arxiv_papers(
    data_dir: Path,
    query: str = "all:sparse attention long context",
    max_results: int = 40,
    download_pdfs: bool = True,
) -> list[dict[str, Any]]:
    """Fetch open-access arXiv papers (metadata + optional PDF text extraction) into `data/arxiv/`."""
    arxiv_dir = data_dir / "arxiv"
    arxiv_dir.mkdir(parents=True, exist_ok=True)

    url = "https://export.arxiv.org/api/query"
    params = {"search_query": query, "start": 0, "max_results": max_results}
    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()

        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        records: list[dict[str, Any]] = []

        for entry in root.findall("atom:entry", ns):
            raw_id = entry.findtext("atom:id", default="", namespaces=ns)
            arxiv_id = raw_id.rsplit("/", 1)[-1].replace("/", "_")
            title = " ".join((entry.findtext("atom:title", default="", namespaces=ns)).split())
            summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns)).split())
            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]

            txt_path = arxiv_dir / f"{arxiv_id}.txt"
            pdf_path = arxiv_dir / f"{arxiv_id}.pdf"
            full_text = ""

            if not txt_path.exists():
                if download_pdfs:
                    try:
                        if not pdf_path.exists():
                            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                            pdf_resp = client.get(pdf_url)
                            if pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF"):
                                pdf_path.write_bytes(pdf_resp.content)
                        if pdf_path.exists():
                            reader = PdfReader(str(pdf_path))
                            pages = [p.extract_text() or "" for p in reader.pages]
                            full_text = "\n\n".join(pages).strip()
                    except (httpx.HTTPError, OSError, ValueError, PdfReadError, KeyError, IndexError):
                        full_text = ""

                if not full_text:
                    full_text = f"TITLE: {title}\nPUBLISHED: {published}\nABSTRACT:\n{summary}"

                header = f"=== ARXIV PAPER: {arxiv_id} | {published} | {title} ===\n"
                txt_path.write_text(header + full_text, encoding="utf-8", errors="replace")
            records.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "published": published,
                    "txt_path": str(txt_path),
                    "pdf_path": str(pdf_path) if pdf_path.exists() else None,
                }
            )
    return records
