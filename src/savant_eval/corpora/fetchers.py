"""Automated real-world corpus fetchers for all 3 tiers (cached under data/).

Supports 100% unmodified IRL data sources:
- Open-source repositories via git clone/fetch with per-file manifests (`data/repos/`)
- SEC EDGAR 10-K/10-Q filings across 12 public companies (`data/sec/`)
- SEC EDGAR official structured XBRL companyfacts JSON (`data/sec/xbrl/`)
- SEC EDGAR real Exhibit-10 material contracts (`data/sec/contracts/`)
- SEC EDGAR native PDF filings/exhibits (`data/sec/pdfs/`)
- arXiv open-access scientific papers + catalog + extracted figure PNGs (`data/arxiv/`)
- GitHub multi-hundred-comment engineering issue/PR threads & CI tracebacks (`data/logs/`)
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from savant_eval.token_utils import count_tokens

DEFAULT_REPOS: dict[str, str] = {
    "fastapi": "https://github.com/fastapi/fastapi.git",
    "starlette": "https://github.com/encode/starlette.git",
    "pydantic": "https://github.com/pydantic/pydantic.git",
}

DEFAULT_HISTORY_REPOS: tuple[str, ...] = ("starlette", "pydantic")

# 12 large-cap public companies for 4.5M+ tokens of real 10-K/10-Q filings + XBRL + EX-10 contracts
DEFAULT_SEC_CIKS: dict[str, str] = {
    "NVDA": "0001045810",
    "AMD": "0000002488",
    "MSFT": "0000789019",
    "AAPL": "0000320193",
    "GOOGL": "0001652044",
    "META": "0001326801",
    "AMZN": "0001018724",
    "TSLA": "0001318605",
    "ORCL": "0001341439",
    "CRM": "0001108524",
    "INTC": "0000050863",
    "AVGO": "0001730168",
}

DEFAULT_ARXIV_QUERIES: tuple[str, ...] = (
    "all:sparse attention long context",
    "all:long context transformer KV cache",
    "all:state space model linear attention long sequence",
    "all:retrieval augmented generation long context",
    "all:long context language model memory compression",
)

DEFAULT_GITHUB_LOG_REPOS: tuple[str, ...] = (
    "fastapi/fastapi",
    "pydantic/pydantic",
    "encode/starlette",
    "python/cpython",
)

_SOURCE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".yaml", ".yml", ".toml", ".md", ".json"
}


def _sec_headers() -> dict[str, str]:
    user_agent = os.environ.get("SEC_USER_AGENT", "SavantEvalResearch contact@example.com")
    return {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "SavantEvalResearch",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _git_output(repo_path: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def fetch_oss_repos(
    data_dir: Path,
    repos: dict[str, str] | None = None,
    max_file_bytes: int = 250_000,
    history_depth: int = 200,
    history_repos: tuple[str, ...] = DEFAULT_HISTORY_REPOS,
) -> dict[str, dict[str, Any]]:
    """Clone/update open-source repos with optional git history and write `<repo>_manifest.json`.

    Never chops files into fragments or flattens blindly without metadata; each manifest records
    every unchopped source file's absolute path, repo-relative path, byte size, and exact BPE
    token count so `RealCorpusPacker` and AST/git oracles can operate directly on real files.
    """
    target_repos = repos or DEFAULT_REPOS
    repos_root = data_dir / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}

    for name, url in target_repos.items():
        repo_path = repos_root / name
        desired_depth = max(1, history_depth) if name in history_repos else 1

        if not repo_path.exists():
            subprocess.run(
                ["git", "clone", "--depth", str(desired_depth), url, str(repo_path)],
                check=True,
                capture_output=True,
            )
        elif desired_depth > 1:
            current_commits = int(_git_output(repo_path, "rev-list", "--count", "HEAD"))
            if current_commits < desired_depth:
                subprocess.run(
                    ["git", "-C", str(repo_path), "fetch", "--depth", str(desired_depth), "origin"],
                    check=True,
                    capture_output=True,
                )

        head_sha = _git_output(repo_path, "rev-parse", "HEAD")
        commit_count = int(_git_output(repo_path, "rev-list", "--count", "HEAD"))

        file_entries: list[dict[str, Any]] = []
        total_bytes = 0
        total_tokens = 0

        for file_path in sorted(repo_path.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(repo_path)
            if any(part.startswith(".") or part in ("node_modules", "__pycache__") for part in rel.parts):
                continue
            if file_path.suffix.lower() not in _SOURCE_EXTENSIONS:
                continue
            size_bytes = file_path.stat().st_size
            if size_bytes == 0 or size_bytes > max_file_bytes:
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            tokens = count_tokens(content)
            total_bytes += size_bytes
            total_tokens += tokens
            file_entries.append(
                {
                    "path": str(file_path.resolve()),
                    "repo_rel_path": rel.as_posix(),
                    "rel_path": f"{name}/{rel.as_posix()}",
                    "extension": file_path.suffix.lower(),
                    "bytes": size_bytes,
                    "tokens": tokens,
                }
            )

        manifest_path = repos_root / f"{name}_manifest.json"
        manifest: dict[str, Any] = {
            "repo": name,
            "url": url,
            "repo_path": str(repo_path.resolve()),
            "head_sha": head_sha,
            "commit_count": commit_count,
            "total_files": len(file_entries),
            "total_bytes": total_bytes,
            "total_tokens": total_tokens,
            "files": file_entries,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summaries[name] = {
            "manifest_path": manifest_path,
            "commit_count": commit_count,
            "total_files": len(file_entries),
            "total_bytes": total_bytes,
            "total_tokens": total_tokens,
        }

    return summaries


def _get_sec_submissions(client: httpx.Client, cache_dir: Path, ticker: str, cik: str) -> dict[str, Any]:
    """Fetch and locally cache SEC EDGAR submissions JSON for a ticker."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cik_padded = cik.zfill(10)
    cache_path = cache_dir / f"{ticker}_CIK{cik_padded}_submissions.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    sub_url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    resp = client.get(sub_url)
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.15)
    return data


def fetch_sec_filings(
    data_dir: Path,
    ciks: dict[str, str] | None = None,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
    max_filings_per_company: int = 6,
) -> list[dict[str, Any]]:
    """Download public SEC EDGAR filings (10-K/10-Q) into `data/sec/` with `filings_manifest.json`."""
    sec_dir = data_dir / "sec"
    sec_dir.mkdir(parents=True, exist_ok=True)
    sub_cache = sec_dir / "_submissions_cache"

    entries: list[dict[str, Any]] = []
    targets = ciks or DEFAULT_SEC_CIKS
    with httpx.Client(headers=_sec_headers(), timeout=45.0, follow_redirects=True) as client:
        for ticker, cik in targets.items():
            cik_int = str(int(cik))
            sub_data = _get_sec_submissions(client, sub_cache, ticker, cik)
            recent = sub_data.get("filings", {}).get("recent", {})

            form_list = recent.get("form", [])
            acc_list = recent.get("accessionNumber", [])
            doc_list = recent.get("primaryDocument", [])
            date_list = recent.get("filingDate", [])

            count = 0
            for form, acc, doc, fdate in zip(form_list, acc_list, doc_list, date_list):
                if form not in forms:
                    continue
                out_path = sec_dir / f"{ticker}_{form}_{fdate}.txt"
                if not out_path.exists():
                    acc_clean = acc.replace("-", "")
                    doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}"
                    try:
                        doc_resp = client.get(doc_url)
                        time.sleep(0.15)
                    except httpx.HTTPError:
                        continue
                    if doc_resp.status_code != 200:
                        continue
                    cleaned = _strip_html(doc_resp.text)
                    header = f"=== SEC FILING: {ticker} | {form} | FILED {fdate} | ACC {acc} ===\n\n"
                    out_path.write_text(header + cleaned, encoding="utf-8")

                text = out_path.read_text(encoding="utf-8", errors="ignore")
                entries.append(
                    {
                        "ticker": ticker,
                        "cik": cik.zfill(10),
                        "form": form,
                        "filing_date": fdate,
                        "accession": acc,
                        "path": str(out_path.resolve()),
                        "bytes": out_path.stat().st_size,
                        "tokens": count_tokens(text),
                    }
                )
                count += 1
                if count >= max_filings_per_company:
                    break

    manifest = {
        "total_files": len(entries),
        "total_tokens": sum(e["tokens"] for e in entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "filings": entries,
    }
    (sec_dir / "filings_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entries


def fetch_sec_xbrl_facts(
    data_dir: Path,
    ciks: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Download official SEC XBRL companyfacts JSON into `data/sec/xbrl/` for numeric ground truth."""
    xbrl_dir = data_dir / "sec" / "xbrl"
    xbrl_dir.mkdir(parents=True, exist_ok=True)
    targets = ciks or DEFAULT_SEC_CIKS
    saved: dict[str, Path] = {}

    with httpx.Client(headers=_sec_headers(), timeout=60.0, follow_redirects=True) as client:
        for ticker, cik in targets.items():
            cik_padded = cik.zfill(10)
            out_path = xbrl_dir / f"{ticker}_CIK{cik_padded}.json"
            if not out_path.exists():
                url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"
                resp = client.get(url)
                resp.raise_for_status()
                out_path.write_bytes(resp.content)
                time.sleep(0.15)
            saved[ticker] = out_path

    return saved


def _parse_exhibit10_links(index_html: str, base_url: str) -> list[dict[str, str]]:
    """Parse SEC `{accession}-index.htm` table rows for real EX-10.* material contract links."""
    matches: list[dict[str, str]] = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", index_html, flags=re.IGNORECASE | re.DOTALL):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.IGNORECASE | re.DOTALL)
        if len(cells) < 4:
            continue
        doc_type = _strip_html(cells[3]).upper()
        if not doc_type.startswith("EX-10"):
            continue
        href_match = re.search(r'href="([^"]+)"', cells[2], flags=re.IGNORECASE)
        if not href_match:
            continue
        href = href_match.group(1)
        # Skip XBRL viewer wrapper links (/ix?doc=...) -> extract raw path
        if "/ix?doc=" in href:
            href = href.split("/ix?doc=", 1)[1]
        if not href.lower().endswith((".htm", ".html", ".txt")):
            continue
        description = _strip_html(cells[1]) or doc_type
        full_url = urljoin("https://www.sec.gov", href) if href.startswith("/") else urljoin(base_url, href)
        matches.append(
            {
                "exhibit_type": doc_type,
                "description": description,
                "url": full_url,
                "filename": Path(href).name,
            }
        )
    return matches


def fetch_sec_exhibit10_contracts(
    data_dir: Path,
    ciks: dict[str, str] | None = None,
    max_contracts_per_company: int = 4,
    min_contract_chars: int = 4_000,
    max_contract_chars: int = 450_000,
) -> list[dict[str, Any]]:
    """Download real SEC Exhibit-10 material contracts into `data/sec/contracts/`."""
    sec_dir = data_dir / "sec"
    contracts_dir = sec_dir / "contracts"
    contracts_dir.mkdir(parents=True, exist_ok=True)
    sub_cache = sec_dir / "_submissions_cache"
    targets = ciks or DEFAULT_SEC_CIKS

    manifest_path = contracts_dir / "contracts_manifest.json"
    existing_by_file: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in prev.get("contracts", []):
                if Path(item["path"]).exists():
                    existing_by_file[Path(item["path"]).name] = item
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    results: list[dict[str, Any]] = []
    with httpx.Client(headers=_sec_headers(), timeout=45.0, follow_redirects=True) as client:
        for ticker, cik in targets.items():
            # Count already cached contracts for this ticker
            cached_for_ticker = [
                v for k, v in existing_by_file.items() if k.startswith(f"{ticker}_")
            ]
            if len(cached_for_ticker) >= max_contracts_per_company:
                results.extend(cached_for_ticker[:max_contracts_per_company])
                continue

            cik_int = str(int(cik))
            sub_data = _get_sec_submissions(client, sub_cache, ticker, cik)
            recent = sub_data.get("filings", {}).get("recent", {})

            saved_count = len(cached_for_ticker)
            results.extend(cached_for_ticker)
            seen_names = {Path(c["path"]).name for c in cached_for_ticker}

            filings_checked = 0
            for form, acc, fdate in zip(
                recent.get("form", []),
                recent.get("accessionNumber", []),
                recent.get("filingDate", []),
            ):
                if form not in ("10-K", "10-Q", "8-K"):
                    continue
                if saved_count >= max_contracts_per_company or filings_checked >= 10:
                    break
                filings_checked += 1
                acc_clean = acc.replace("-", "")
                base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/"
                index_url = f"{base_url}{acc}-index.htm"
                try:
                    idx_resp = client.get(index_url)
                    time.sleep(0.15)
                except httpx.HTTPError:
                    continue
                if idx_resp.status_code != 200:
                    continue

                ex_links = _parse_exhibit10_links(idx_resp.text, base_url)
                for ex in ex_links:
                    if saved_count >= max_contracts_per_company:
                        break
                    safe_ex = re.sub(r"[^A-Za-z0-9._-]+", "_", ex["exhibit_type"])
                    fname = f"{ticker}_{form}_{fdate}_{safe_ex}.txt"
                    if fname in seen_names:
                        continue
                    out_path = contracts_dir / fname
                    if not out_path.exists():
                        try:
                            c_resp = client.get(ex["url"])
                            time.sleep(0.15)
                        except httpx.HTTPError:
                            continue
                        if c_resp.status_code != 200:
                            continue
                        cleaned = _strip_html(c_resp.text)
                        if len(cleaned) < min_contract_chars or len(cleaned) > max_contract_chars:
                            continue
                        header = (
                            f"=== SEC MATERIAL CONTRACT: {ticker} | {form} | FILED {fdate} | "
                            f"{ex['exhibit_type']} | {ex['description']} ===\n\n"
                        )
                        out_path.write_text(header + cleaned, encoding="utf-8")

                    text = out_path.read_text(encoding="utf-8", errors="ignore")
                    entry = {
                        "ticker": ticker,
                        "form": form,
                        "filing_date": fdate,
                        "exhibit_type": ex["exhibit_type"],
                        "description": ex["description"],
                        "source_url": ex["url"],
                        "path": str(out_path.resolve()),
                        "bytes": out_path.stat().st_size,
                        "tokens": count_tokens(text),
                    }
                    results.append(entry)
                    seen_names.add(fname)
                    saved_count += 1

    manifest = {
        "total_contracts": len(results),
        "total_tokens": sum(r["tokens"] for r in results),
        "total_bytes": sum(r["bytes"] for r in results),
        "contracts": results,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return results


def fetch_sec_pdfs(
    data_dir: Path,
    ciks: dict[str, str] | None = None,
    min_pdfs: int = 3,
    min_pdf_bytes: int = 25_000,
    max_pdf_bytes: int = 8_000_000,
) -> list[dict[str, Any]]:
    """Download real native SEC EDGAR PDF exhibits (e.g., from ARS / 8-K / 10-K / DEF 14A)."""
    sec_dir = data_dir / "sec"
    pdfs_dir = sec_dir / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    sub_cache = sec_dir / "_submissions_cache"
    targets = ciks or DEFAULT_SEC_CIKS

    saved: list[dict[str, Any]] = []
    for existing in sorted(pdfs_dir.glob("*.pdf")):
        if existing.stat().st_size >= min_pdf_bytes:
            try:
                reader = PdfReader(str(existing))
                saved.append(
                    {
                        "filename": existing.name,
                        "path": str(existing.resolve()),
                        "bytes": existing.stat().st_size,
                        "pages": len(reader.pages),
                    }
                )
            except (OSError, PdfReadError, ValueError):
                continue

    if len(saved) < min_pdfs:
        seen_names = {s["filename"] for s in saved}
        with httpx.Client(headers=_sec_headers(), timeout=45.0, follow_redirects=True) as client:
            for ticker, cik in targets.items():
                if len(saved) >= min_pdfs:
                    break
                cik_int = str(int(cik))
                sub_data = _get_sec_submissions(client, sub_cache, ticker, cik)
                recent = sub_data.get("filings", {}).get("recent", {})

                checked = 0
                for form, acc, fdate in zip(
                    recent.get("form", []),
                    recent.get("accessionNumber", []),
                    recent.get("filingDate", []),
                ):
                    if len(saved) >= min_pdfs or checked >= 12:
                        break
                    if form not in ("ARS", "10-K", "10-Q", "8-K", "DEF 14A", "DEFA14A"):
                        continue
                    checked += 1
                    acc_clean = acc.replace("-", "")
                    idx_json_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/index.json"
                    try:
                        resp = client.get(idx_json_url)
                        time.sleep(0.15)
                    except httpx.HTTPError:
                        continue
                    if resp.status_code != 200:
                        continue
                    items = resp.json().get("directory", {}).get("item", [])
                    for item in items:
                        name = str(item.get("name", ""))
                        if not name.lower().endswith(".pdf"):
                            continue
                        size_str = str(item.get("size", "")).strip()
                        if size_str.isdigit():
                            sz = int(size_str)
                            if sz < min_pdf_bytes or sz > max_pdf_bytes:
                                continue
                        safe_form = re.sub(r"[^A-Za-z0-9_-]+", "", form)
                        out_name = f"{ticker}_{safe_form}_{fdate}_{name}"
                        if out_name in seen_names:
                            continue
                        pdf_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{name}"
                        try:
                            p_resp = client.get(pdf_url)
                            time.sleep(0.15)
                        except httpx.HTTPError:
                            continue
                        if p_resp.status_code != 200 or not p_resp.content.startswith(b"%PDF"):
                            continue
                        if not (min_pdf_bytes <= len(p_resp.content) <= max_pdf_bytes):
                            continue
                        out_path = pdfs_dir / out_name
                        out_path.write_bytes(p_resp.content)
                        try:
                            reader = PdfReader(str(out_path))
                            n_pages = len(reader.pages)
                            # Ensure the PDF has extractable text so it's usable in finance evals
                            sample_text = "".join((p.extract_text() or "") for p in reader.pages[:3]).strip()
                            if len(sample_text) < 200:
                                out_path.unlink(missing_ok=True)
                                continue
                        except (OSError, PdfReadError, ValueError):
                            out_path.unlink(missing_ok=True)
                            continue
                        saved.append(
                            {
                                "ticker": ticker,
                                "form": form,
                                "filing_date": fdate,
                                "filename": out_name,
                                "source_url": pdf_url,
                                "path": str(out_path.resolve()),
                                "bytes": out_path.stat().st_size,
                                "pages": n_pages,
                            }
                        )
                        seen_names.add(out_name)
                        break  # 1 PDF per company to get diverse tickers

    manifest = {"total_pdfs": len(saved), "pdfs": saved}
    (pdfs_dir / "pdfs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return saved


def fetch_arxiv_papers(
    data_dir: Path,
    queries: tuple[str, ...] | list[str] | None = None,
    max_results: int = 215,
    download_pdfs: bool = True,
) -> list[dict[str, Any]]:
    """Fetch 150-180 open-access arXiv papers across focused ML/systems queries + `catalog.json`."""
    arxiv_dir = data_dir / "arxiv"
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    search_queries = list(queries) if queries else list(DEFAULT_ARXIV_QUERIES)
    per_query = max(25, (max_results // len(search_queries)) + 15)

    catalog_path = arxiv_dir / "catalog.json"
    existing_catalog: dict[str, dict[str, Any]] = {}
    if catalog_path.exists():
        try:
            prev = json.loads(catalog_path.read_text(encoding="utf-8"))
            for rec in prev.get("papers", []):
                if rec.get("arxiv_id") and Path(rec.get("txt_path", "")).exists():
                    existing_catalog[rec["arxiv_id"]] = rec
        except (OSError, json.JSONDecodeError):
            pass

    url = "https://export.arxiv.org/api/query"
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    records_by_id: dict[str, dict[str, Any]] = dict(existing_catalog)

    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        for q_idx, q in enumerate(search_queries):
            if len(records_by_id) >= max_results:
                break
            if q_idx > 0:
                time.sleep(3.0)  # Polite arXiv API rate limit
            params = {"search_query": q, "start": 0, "max_results": per_query}
            try:
                resp = client.get(url, params=params)
                resp.raise_for_status()
            except httpx.HTTPError:
                continue

            root = ET.fromstring(resp.text)
            for entry in root.findall("atom:entry", ns):
                if len(records_by_id) >= max_results:
                    break
                raw_id = entry.findtext("atom:id", default="", namespaces=ns)
                arxiv_id = raw_id.rsplit("/", 1)[-1].replace("/", "_")
                if not arxiv_id:
                    continue

                title = " ".join((entry.findtext("atom:title", default="", namespaces=ns)).split())
                summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns)).split())
                published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
                authors = [
                    " ".join((a.findtext("atom:name", default="", namespaces=ns)).split())
                    for a in entry.findall("atom:author", ns)
                ]
                categories = [
                    c.attrib.get("term", "")
                    for c in entry.findall("atom:category", ns)
                    if c.attrib.get("term")
                ]

                txt_path = arxiv_dir / f"{arxiv_id}.txt"
                pdf_path = arxiv_dir / f"{arxiv_id}.pdf"
                full_text = ""

                if not txt_path.exists():
                    if download_pdfs:
                        try:
                            if not pdf_path.exists():
                                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                                pdf_resp = client.get(pdf_url, timeout=30.0)
                                time.sleep(0.35)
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

                # Compute exact token count once and store in catalog
                if arxiv_id in existing_catalog and existing_catalog[arxiv_id].get("token_count", 0) > 0:
                    tok_count = existing_catalog[arxiv_id]["token_count"]
                else:
                    tok_count = count_tokens(txt_path.read_text(encoding="utf-8", errors="ignore"))

                records_by_id[arxiv_id] = {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "authors": authors,
                    "published": published,
                    "categories": categories,
                    "abstract": summary,
                    "txt_path": str(txt_path.resolve()),
                    "pdf_path": str(pdf_path.resolve()) if pdf_path.exists() else None,
                    "token_count": tok_count,
                }

    records = list(records_by_id.values())
    catalog = {
        "total_papers": len(records),
        "total_tokens": sum(r["token_count"] for r in records),
        "papers": records,
    }
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return records


def extract_arxiv_figure_images(
    data_dir: Path,
    max_figures: int = 12,
    min_width: int = 320,
    min_height: int = 200,
) -> list[dict[str, Any]]:
    """Extract real embedded figures/charts as PNGs from downloaded arXiv PDFs into `data/arxiv/figures/`."""
    arxiv_dir = data_dir / "arxiv"
    figures_dir = arxiv_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = figures_dir / "figures_manifest.json"

    extracted: list[dict[str, Any]] = []
    seen_papers: set[str] = set()

    for pdf_path in sorted(arxiv_dir.glob("*.pdf")):
        if len(extracted) >= max_figures:
            break
        arxiv_id = pdf_path.stem
        if arxiv_id in seen_papers:
            continue
        try:
            reader = PdfReader(str(pdf_path))
        except (OSError, PdfReadError, ValueError):
            continue

        found_for_paper = False
        for page_idx, page in enumerate(reader.pages):
            if found_for_paper or len(extracted) >= max_figures:
                break
            try:
                images = list(page.images)
            except (PdfReadError, KeyError, ValueError, OSError, NotImplementedError, TypeError):
                images = []
            if not images:
                continue
            page_text = (page.extract_text() or "").strip()
            cap_match = re.search(
                r"(Figure\s+\d+[:.][^\n]{15,350})",
                page_text,
                flags=re.IGNORECASE,
            )
            caption = " ".join(cap_match.group(1).split()) if cap_match else ""

            for img_idx, img_file in enumerate(images):
                try:
                    pil_img = Image.open(io.BytesIO(img_file.data))
                    w, h = pil_img.size
                    if w < min_width or h < min_height:
                        continue
                    # Skip extreme banner strips or near-blank images
                    aspect = max(w / max(h, 1), h / max(w, 1))
                    if aspect > 5.0:
                        continue
                    out_path = figures_dir / f"{arxiv_id}_p{page_idx + 1}_img{img_idx + 1}.png"
                    pil_img.convert("RGB").save(out_path, format="PNG")
                except (UnidentifiedImageError, OSError, ValueError):
                    continue

                extracted.append(
                    {
                        "arxiv_id": arxiv_id,
                        "page": page_idx + 1,
                        "width": w,
                        "height": h,
                        "caption": caption,
                        "page_text_excerpt": page_text[:1200],
                        "image_path": str(out_path.resolve()),
                        "paper_txt_path": str((arxiv_dir / f"{arxiv_id}.txt").resolve()),
                    }
                )
                seen_papers.add(arxiv_id)
                found_for_paper = True
                break

    manifest = {"total_figures": len(extracted), "figures": extracted}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return extracted


def fetch_github_issues_and_ci_logs(
    data_dir: Path,
    repos: tuple[str, ...] | list[str] | None = None,
    target_tokens: int = 1_800_000,
    max_issues_per_repo: int = 10,
) -> list[dict[str, Any]]:
    """Fetch real high-comment GitHub Issue/PR threads & CI tracebacks into `data/logs/`."""
    logs_dir = data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    target_repos = list(repos) if repos else list(DEFAULT_GITHUB_LOG_REPOS)
    manifest_path = logs_dir / "logs_manifest.json"

    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in prev.get("logs", []):
                if Path(item.get("path", "")).exists():
                    existing[Path(item["path"]).name] = item
        except (OSError, json.JSONDecodeError):
            pass

    entries: list[dict[str, Any]] = list(existing.values())
    total_tokens = sum(e.get("tokens", 0) for e in entries)
    seen_files = set(existing.keys())

    if total_tokens < target_tokens:
        with httpx.Client(headers=_github_headers(), timeout=30.0, follow_redirects=True) as client:
            for repo_full in target_repos:
                if total_tokens >= target_tokens:
                    break
                repo_slug = repo_full.replace("/", "_")
                issues_url = f"https://api.github.com/repos/{repo_full}/issues"
                try:
                    resp = client.get(
                        issues_url,
                        params={
                            "state": "all",
                            "sort": "comments",
                            "direction": "desc",
                            "per_page": max_issues_per_repo,
                        },
                    )
                except httpx.HTTPError:
                    continue
                if resp.status_code == 403:
                    # Rate-limited (unauthenticated GitHub API cap); stop gracefully and keep cached files
                    break
                if resp.status_code != 200:
                    continue

                for issue in resp.json():
                    if total_tokens >= target_tokens:
                        break
                    num = issue.get("number")
                    if not num:
                        continue
                    fname = f"{repo_slug}_issue_{num}.txt"
                    if fname in seen_files:
                        continue

                    comments_url = issue.get("comments_url")
                    comments_data: list[dict[str, Any]] = []
                    if comments_url:
                        for page in (1, 2):
                            try:
                                c_resp = client.get(comments_url, params={"per_page": 100, "page": page})
                            except httpx.HTTPError:
                                break
                            if c_resp.status_code == 403:
                                break
                            if c_resp.status_code != 200:
                                break
                            batch = c_resp.json()
                            if not batch:
                                break
                            comments_data.extend(batch)
                            if len(batch) < 100:
                                break

                    title = str(issue.get("title", "")).strip()
                    author = str((issue.get("user") or {}).get("login", "unknown"))
                    created = str(issue.get("created_at", ""))
                    state = str(issue.get("state", ""))
                    body = str(issue.get("body") or "")

                    parts = [
                        f"=== GITHUB ISSUE THREAD: {repo_full}#{num} | STATE={state} | CREATED={created} ===",
                        f"TITLE: {title}",
                        f"AUTHOR: {author}",
                        f"COMMENTS_FETCHED: {len(comments_data)}",
                        "",
                        body,
                        "",
                    ]
                    for idx, cm in enumerate(comments_data, start=1):
                        c_author = str((cm.get("user") or {}).get("login", "unknown"))
                        c_time = str(cm.get("created_at", ""))
                        c_body = str(cm.get("body") or "")
                        parts.append(f"--- COMMENT #{idx} | {c_author} | {c_time} ---\n{c_body}\n")

                    full_text = "\n".join(parts)
                    out_path = logs_dir / fname
                    out_path.write_text(full_text, encoding="utf-8", errors="replace")
                    toks = count_tokens(full_text)
                    total_tokens += toks
                    entry = {
                        "repo": repo_full,
                        "issue_number": num,
                        "title": title,
                        "state": state,
                        "created_at": created,
                        "comment_count": len(comments_data),
                        "path": str(out_path.resolve()),
                        "bytes": out_path.stat().st_size,
                        "tokens": toks,
                    }
                    entries.append(entry)
                    seen_files.add(fname)

    manifest = {
        "total_threads": len(entries),
        "total_tokens": sum(e.get("tokens", 0) for e in entries),
        "total_bytes": sum(e.get("bytes", 0) for e in entries),
        "logs": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entries


def summarize_corpus_tokens(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Inspect manifests under `data_dir` and return per-domain real token & asset coverage."""
    summary: dict[str, dict[str, Any]] = {}

    # Repos
    repo_tokens = 0
    repo_files = 0
    for mp in sorted((data_dir / "repos").glob("*_manifest.json")) if (data_dir / "repos").exists() else []:
        data = json.loads(mp.read_text(encoding="utf-8"))
        repo_tokens += int(data.get("total_tokens", 0))
        repo_files += int(data.get("total_files", 0))
    summary["repos"] = {"files": repo_files, "tokens": repo_tokens}

    # SEC filings
    sec_mp = data_dir / "sec" / "filings_manifest.json"
    if sec_mp.exists():
        d = json.loads(sec_mp.read_text(encoding="utf-8"))
        summary["sec"] = {"files": d.get("total_files", 0), "tokens": d.get("total_tokens", 0)}
    else:
        summary["sec"] = {"files": 0, "tokens": 0}

    # SEC XBRL
    xbrl_dir = data_dir / "sec" / "xbrl"
    xbrl_files = list(xbrl_dir.glob("*.json")) if xbrl_dir.exists() else []
    summary["xbrl"] = {"files": len(xbrl_files), "tokens": 0}

    # SEC Exhibit-10 contracts
    con_mp = data_dir / "sec" / "contracts" / "contracts_manifest.json"
    if con_mp.exists():
        d = json.loads(con_mp.read_text(encoding="utf-8"))
        summary["contracts"] = {"files": d.get("total_contracts", 0), "tokens": d.get("total_tokens", 0)}
    else:
        summary["contracts"] = {"files": 0, "tokens": 0}

    # SEC native PDFs
    pdf_mp = data_dir / "sec" / "pdfs" / "pdfs_manifest.json"
    if pdf_mp.exists():
        d = json.loads(pdf_mp.read_text(encoding="utf-8"))
        summary["pdfs"] = {"files": d.get("total_pdfs", 0), "tokens": 0}
    else:
        summary["pdfs"] = {"files": 0, "tokens": 0}

    # arXiv papers
    arxiv_mp = data_dir / "arxiv" / "catalog.json"
    if arxiv_mp.exists():
        d = json.loads(arxiv_mp.read_text(encoding="utf-8"))
        summary["arxiv"] = {"files": d.get("total_papers", 0), "tokens": d.get("total_tokens", 0)}
    else:
        summary["arxiv"] = {"files": 0, "tokens": 0}

    # arXiv figures
    fig_mp = data_dir / "arxiv" / "figures" / "figures_manifest.json"
    if fig_mp.exists():
        d = json.loads(fig_mp.read_text(encoding="utf-8"))
        summary["figures"] = {"files": d.get("total_figures", 0), "tokens": 0}
    else:
        summary["figures"] = {"files": 0, "tokens": 0}

    # GitHub logs
    logs_mp = data_dir / "logs" / "logs_manifest.json"
    if logs_mp.exists():
        d = json.loads(logs_mp.read_text(encoding="utf-8"))
        summary["logs"] = {"files": d.get("total_threads", 0), "tokens": d.get("total_tokens", 0)}
    else:
        summary["logs"] = {"files": 0, "tokens": 0}

    return summary
