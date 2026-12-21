"""Zero-synthetic real-world corpus packer (`RealCorpusPacker`).

Replaces the deleted synthetic haystack generator completely.
Guarantees:
  - Concatenates ONLY whole, unmodified, unchopped real documents from `data/`.
  - Places designated real anchor documents at target fractional depths (5%, 25%, 50%, 75%, 95%)
    at whole-document boundaries — zero mid-sentence slicing, zero synthetic banners.
  - Raises an actionable `FileNotFoundError` whenever `data/` lacks enough IRL tokens for a
    requested context length (zero synthetic fallback).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from savant_eval.token_utils import fast_estimate_tokens


@dataclass
class RealDocument:
    """Metadata and lazy loader for a single whole, unchopped real-world document on disk."""

    path: Path
    label: str
    tokens: int
    domain: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    _cached_text: str | None = field(default=None, repr=False)

    def read_text(self, override_text: str | None = None) -> str:
        """Read the full unmodified document text (or an exact real-file override such as a git revert)."""
        if override_text is not None:
            raw = override_text
        elif self._cached_text is not None:
            raw = self._cached_text
        else:
            raw = self.path.read_text(encoding="utf-8", errors="replace")
            self._cached_text = raw

        # SEC filings, arXiv papers, contracts, and GitHub logs already begin with factual source headers.
        # Raw repository source files get a lightweight neutral filepath header so file paths are unambiguous.
        if self.domain == "repos" and not raw.startswith("# FILE:") and not raw.startswith("=== "):
            return f"# FILE: {self.label}\n{raw.rstrip()}\n"
        return raw.rstrip() + "\n"


def _coerce_doc(item: Path | RealDocument, domain_hint: str = "unknown") -> RealDocument:
    if isinstance(item, RealDocument):
        return item
    p = Path(item)
    if not p.exists():
        raise FileNotFoundError(
            f"Real corpus document not found: {p}. Run `uv run savant-eval fetch {domain_hint}` first."
        )
    text = p.read_text(encoding="utf-8", errors="replace")
    return RealDocument(
        path=p.resolve(),
        label=p.name,
        tokens=fast_estimate_tokens(text),
        domain=domain_hint,
        _cached_text=text,
    )


def pack_whole_documents(
    files: list[Path | RealDocument],
    target_tokens: int,
    anchor_docs: list[Path | RealDocument] | None = None,
    anchor_positions: list[float] | None = None,
    seed: int = 42,
    file_overrides: dict[str, str] | None = None,
    domain_hint: str = "all",
    preserve_order: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Pack whole, unchopped real documents up to `target_tokens` with document-level anchor placement.

    Args:
        files: Background pool of real documents on disk.
        target_tokens: Desired context budget in tokens.
        anchor_docs: Real documents guaranteed to be included at `anchor_positions`.
        anchor_positions: Fractional depths in `[0.0, 1.0]` corresponding 1-to-1 with `anchor_docs`.
            Defaults to evenly spaced depths across `[0.15, 0.85]` if omitted.
        seed: Deterministic RNG seed for document-level shuffling when `preserve_order=False`.
        file_overrides: Optional mapping from `doc.label` or resolved path string to replacement
            full-file text (e.g., real pre-fix file content checked out from git history).
        domain_hint: Domain name included in the actionable `FileNotFoundError` fetch hint.
        preserve_order: Keep `files` in their supplied order rather than shuffling at doc level.

    Returns:
        `(packed_corpus_text, metadata_dict)` containing `doc_count`, `actual_tokens_est`,
        `anchor_char_offsets`, `anchor_depth_pct`, `source_files`, and `zero_synthetic=True`.

    Raises:
        FileNotFoundError: If available IRL tokens are below 90% of `target_tokens` (never falls back
            to synthetic filler).
    """
    overrides = file_overrides or {}
    anchors = [_coerce_doc(a, domain_hint=domain_hint) for a in (anchor_docs or [])]
    anchor_paths = {a.path.resolve() for a in anchors}
    anchor_labels = {a.label for a in anchors}

    bg_pool: list[RealDocument] = []
    seen_paths: set[Path] = set(anchor_paths)
    for item in files:
        doc = _coerce_doc(item, domain_hint=domain_hint)
        rp = doc.path.resolve()
        if rp in seen_paths or doc.label in anchor_labels:
            continue
        seen_paths.add(rp)
        bg_pool.append(doc)

    # Validate total real token availability strictly (zero synthetic fallback!)
    anchor_tokens = sum(a.tokens for a in anchors)
    total_avail_tokens = anchor_tokens + sum(d.tokens for d in bg_pool)
    min_required = max(1, int(target_tokens * 0.90))
    if not (anchors or bg_pool) or total_avail_tokens < min_required:
        raise FileNotFoundError(
            f"Insufficient real-world corpus tokens for domain '{domain_hint}': "
            f"requested {target_tokens:,} tokens (min {min_required:,}), "
            f"but only {total_avail_tokens:,} real tokens are available across "
            f"{len(anchors) + len(bg_pool)} files. "
            f"Run `uv run savant-eval fetch {domain_hint}` to download real data. "
            f"Synthetic fallback is permanently disabled."
        )

    # Compute anchor depths
    if anchors:
        if anchor_positions is None:
            if len(anchors) == 1:
                positions = [0.50]
            else:
                positions = [0.15 + 0.70 * (i / (len(anchors) - 1)) for i in range(len(anchors))]
        else:
            if len(anchor_positions) != len(anchors):
                raise ValueError(
                    f"anchor_positions length ({len(anchor_positions)}) must match "
                    f"anchor_docs length ({len(anchors)})."
                )
            positions = [max(0.0, min(1.0, float(p))) for p in anchor_positions]
    else:
        positions = []

    # Deterministically select whole background documents to reach target_tokens without chopping
    ordered_bg = list(bg_pool)
    if not preserve_order:
        rng = random.Random(seed)
        rng.shuffle(ordered_bg)

    bg_budget = max(0, target_tokens - anchor_tokens)
    selected_bg: list[RealDocument] = []
    bg_tokens = 0
    # Upper slack allows finishing with a whole coherent file rather than slicing mid-file
    max_overshoot = max(8_000, int(target_tokens * 0.12))

    for doc in ordered_bg:
        if bg_tokens >= bg_budget:
            break
        remaining = bg_budget - bg_tokens
        # If this single file would blow way past target_tokens and we still have plenty of smaller docs, skip it
        if doc.tokens > remaining + max_overshoot and bg_tokens > 0:
            continue
        selected_bg.append(doc)
        bg_tokens += doc.tokens

    # Second pass if large-doc skips left us under 90% of target_tokens
    if anchor_tokens + bg_tokens < min_required:
        selected_set = {d.path.resolve() for d in selected_bg}
        for doc in ordered_bg:
            if doc.path.resolve() in selected_set:
                continue
            selected_bg.append(doc)
            selected_set.add(doc.path.resolve())
            bg_tokens += doc.tokens
            if anchor_tokens + bg_tokens >= target_tokens:
                break

    # Interleave anchors at their target fractional token depths on whole-document boundaries
    scheduled_anchors = sorted(zip(positions, anchors), key=lambda pair: pair[0])
    total_planned_tokens = max(1, anchor_tokens + bg_tokens)

    final_docs: list[tuple[RealDocument, bool]] = []  # (doc, is_anchor)
    emitted_tokens = 0
    bg_idx = 0

    for target_depth, anchor_doc in scheduled_anchors:
        target_tok_offset = target_depth * total_planned_tokens
        while bg_idx < len(selected_bg):
            next_bg = selected_bg[bg_idx]
            # Stop right before the background doc that would cross target_tok_offset
            # (choose whichever boundary is closer to target_tok_offset)
            dist_before = abs(emitted_tokens - target_tok_offset)
            dist_after = abs((emitted_tokens + next_bg.tokens) - target_tok_offset)
            if emitted_tokens >= target_tok_offset or dist_before < dist_after:
                break
            final_docs.append((next_bg, False))
            emitted_tokens += next_bg.tokens
            bg_idx += 1

        final_docs.append((anchor_doc, True))
        emitted_tokens += anchor_doc.tokens

    while bg_idx < len(selected_bg):
        final_docs.append((selected_bg[bg_idx], False))
        emitted_tokens += selected_bg[bg_idx].tokens
        bg_idx += 1

    # Assemble final string and record exact character offsets for every anchor
    separator = "\n\n"
    chunks: list[str] = []
    cursor = 0
    anchor_char_offsets: dict[str, dict[str, int]] = {}
    source_files: list[str] = []
    source_paths: list[str] = []

    for idx, (doc, is_anchor) in enumerate(final_docs):
        if idx > 0:
            chunks.append(separator)
            cursor += len(separator)

        override = overrides.get(doc.label) or overrides.get(str(doc.path.resolve()))
        text = doc.read_text(override_text=override)
        start = cursor
        chunks.append(text)
        cursor += len(text)
        if is_anchor:
            anchor_char_offsets[doc.label] = {"start": start, "end": cursor}
        source_files.append(doc.label)
        source_paths.append(str(doc.path.resolve()))

    corpus = "".join(chunks)
    total_chars = max(1, len(corpus))
    anchor_depth_pct = {
        label: round(100.0 * bounds["start"] / total_chars, 2)
        for label, bounds in anchor_char_offsets.items()
    }

    metadata: dict[str, Any] = {
        "doc_count": len(final_docs),
        "actual_tokens_est": emitted_tokens,
        "total_chars": len(corpus),
        "anchor_char_offsets": anchor_char_offsets,
        "anchor_depth_pct": anchor_depth_pct,
        "source_files": source_files,
        "source_paths": source_paths,
        "zero_synthetic": True,
        "domain": domain_hint,
    }
    return corpus, metadata


class RealCorpusPacker:
    """High-level loader & packer over `data/` manifests for all IRL evaluation domains."""

    def __init__(self, data_dir: Path, seed: int = 42) -> None:
        self.data_dir = Path(data_dir)
        self.seed = seed

    def load_repo_documents(
        self,
        repos: tuple[str, ...] | list[str] | None = None,
        extensions: set[str] | None = None,
        exclude_tests: bool = False,
    ) -> list[RealDocument]:
        """Load whole unchopped source files indexed in `data/repos/*_manifest.json`."""
        repos_dir = self.data_dir / "repos"
        manifests = sorted(repos_dir.glob("*_manifest.json")) if repos_dir.exists() else []
        if not manifests:
            raise FileNotFoundError(
                f"No repository manifests found in {repos_dir}. "
                "Run `uv run savant-eval fetch repos` first."
            )

        wanted_repos = set(repos) if repos else None
        docs: list[RealDocument] = []
        for mp in manifests:
            data = json.loads(mp.read_text(encoding="utf-8"))
            repo_name = data.get("repo", mp.stem.replace("_manifest", ""))
            if wanted_repos is not None and repo_name not in wanted_repos:
                continue
            for f in data.get("files", []):
                ext = str(f.get("extension", "")).lower()
                if extensions is not None and ext not in extensions:
                    continue
                repo_rel = str(f.get("repo_rel_path", ""))
                if exclude_tests and (
                    repo_rel.startswith(("tests/", "test_")) or "/tests/" in repo_rel
                ):
                    continue
                p = Path(f["path"])
                if not p.exists():
                    continue
                docs.append(
                    RealDocument(
                        path=p,
                        label=str(f["rel_path"]),
                        tokens=int(f["tokens"]),
                        domain="repos",
                        metadata={
                            "repo": repo_name,
                            "repo_rel_path": repo_rel,
                            "extension": ext,
                            "bytes": int(f.get("bytes", 0)),
                        },
                    )
                )
        return docs

    def load_sec_documents(
        self,
        tickers: set[str] | list[str] | None = None,
        forms: set[str] | tuple[str, ...] | None = None,
    ) -> list[RealDocument]:
        """Load whole unchopped SEC 10-K/10-Q filings from `data/sec/filings_manifest.json`."""
        mp = self.data_dir / "sec" / "filings_manifest.json"
        if not mp.exists():
            raise FileNotFoundError(
                f"SEC filings manifest missing: {mp}. Run `uv run savant-eval fetch sec` first."
            )
        data = json.loads(mp.read_text(encoding="utf-8"))
        wanted_tickers = {t.upper() for t in tickers} if tickers else None
        wanted_forms = set(forms) if forms else None
        docs: list[RealDocument] = []
        for item in data.get("filings", []):
            ticker = str(item.get("ticker", "")).upper()
            form = str(item.get("form", ""))
            if wanted_tickers is not None and ticker not in wanted_tickers:
                continue
            if wanted_forms is not None and form not in wanted_forms:
                continue
            p = Path(item["path"])
            if not p.exists():
                continue
            docs.append(
                RealDocument(
                    path=p,
                    label=p.name,
                    tokens=int(item["tokens"]),
                    domain="sec",
                    metadata={
                        "ticker": ticker,
                        "cik": item.get("cik", ""),
                        "form": form,
                        "filing_date": item.get("filing_date", ""),
                        "accession": item.get("accession", ""),
                    },
                )
            )
        return docs

    def load_contract_documents(
        self,
        tickers: set[str] | list[str] | None = None,
    ) -> list[RealDocument]:
        """Load whole real SEC Exhibit-10 contracts from `data/sec/contracts/contracts_manifest.json`."""
        mp = self.data_dir / "sec" / "contracts" / "contracts_manifest.json"
        if not mp.exists():
            raise FileNotFoundError(
                f"SEC contracts manifest missing: {mp}. Run `uv run savant-eval fetch contracts` first."
            )
        data = json.loads(mp.read_text(encoding="utf-8"))
        wanted_tickers = {t.upper() for t in tickers} if tickers else None
        docs: list[RealDocument] = []
        for item in data.get("contracts", []):
            ticker = str(item.get("ticker", "")).upper()
            if wanted_tickers is not None and ticker not in wanted_tickers:
                continue
            p = Path(item["path"])
            if not p.exists():
                continue
            docs.append(
                RealDocument(
                    path=p,
                    label=p.name,
                    tokens=int(item["tokens"]),
                    domain="contracts",
                    metadata={
                        "ticker": ticker,
                        "form": item.get("form", ""),
                        "filing_date": item.get("filing_date", ""),
                        "exhibit_type": item.get("exhibit_type", ""),
                        "description": item.get("description", ""),
                    },
                )
            )
        return docs

    def load_arxiv_documents(self, max_papers: int | None = None) -> list[RealDocument]:
        """Load whole unchopped arXiv papers from `data/arxiv/catalog.json`."""
        mp = self.data_dir / "arxiv" / "catalog.json"
        if not mp.exists():
            raise FileNotFoundError(
                f"arXiv catalog missing: {mp}. Run `uv run savant-eval fetch arxiv` first."
            )
        data = json.loads(mp.read_text(encoding="utf-8"))
        docs: list[RealDocument] = []
        for item in data.get("papers", []):
            p = Path(item["txt_path"])
            if not p.exists():
                continue
            docs.append(
                RealDocument(
                    path=p,
                    label=str(item["arxiv_id"]),
                    tokens=int(item["token_count"]),
                    domain="arxiv",
                    metadata={
                        "arxiv_id": item.get("arxiv_id", ""),
                        "title": item.get("title", ""),
                        "authors": item.get("authors", []),
                        "published": item.get("published", ""),
                        "categories": item.get("categories", []),
                        "abstract": item.get("abstract", ""),
                        "pdf_path": item.get("pdf_path"),
                    },
                )
            )
            if max_papers is not None and len(docs) >= max_papers:
                break
        return docs

    def load_log_documents(self) -> list[RealDocument]:
        """Load real GitHub issue/PR engineering threads from `data/logs/logs_manifest.json`."""
        mp = self.data_dir / "logs" / "logs_manifest.json"
        if not mp.exists():
            raise FileNotFoundError(
                f"GitHub logs manifest missing: {mp}. Run `uv run savant-eval fetch logs` first."
            )
        data = json.loads(mp.read_text(encoding="utf-8"))
        docs: list[RealDocument] = []
        for item in data.get("logs", []):
            p = Path(item["path"])
            if not p.exists():
                continue
            docs.append(
                RealDocument(
                    path=p,
                    label=p.name,
                    tokens=int(item["tokens"]),
                    domain="logs",
                    metadata={
                        "repo": item.get("repo", ""),
                        "issue_number": item.get("issue_number"),
                        "title": item.get("title", ""),
                        "state": item.get("state", ""),
                        "comment_count": item.get("comment_count", 0),
                    },
                )
            )
        return docs

    def pack(
        self,
        files: list[Path | RealDocument],
        target_tokens: int,
        anchor_docs: list[Path | RealDocument] | None = None,
        anchor_positions: list[float] | None = None,
        seed_offset: int = 0,
        file_overrides: dict[str, str] | None = None,
        domain_hint: str = "all",
        preserve_order: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Pack whole real documents using this packer's base seed + `seed_offset`."""
        return pack_whole_documents(
            files=files,
            target_tokens=target_tokens,
            anchor_docs=anchor_docs,
            anchor_positions=anchor_positions,
            seed=self.seed + seed_offset,
            file_overrides=file_overrides,
            domain_hint=domain_hint,
            preserve_order=preserve_order,
        )
