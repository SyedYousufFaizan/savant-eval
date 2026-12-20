"""High-entropy, realistic multi-domain haystack builder scaling cleanly to 4M tokens.

Why this matters for Subquadratic Sparse Attention (SSA):
Naive NIAH benchmarks repeat identical Paul Graham essays or lorem ipsum. That lets sparse
attention routers trivially spot the lone out-of-distribution needle. This builder generates
thousands of distinct, realistic technical memos, RFCs, service logs, compliance notes, and
financial summaries (or mixes in real fetched text from `data/`), with unique IDs, dates,
metrics, and entities — and inserts needles/clues at exact fractional depths.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from savant_eval.token_utils import fast_estimate_tokens

_REGIONS = [
    "us-east-1", "us-west-2", "eu-central-1", "eu-west-1", "ap-southeast-1",
    "ap-northeast-1", "ca-central-1", "sa-east-1", "me-central-1", "af-south-1",
]
_SERVICES = [
    "ledger-ingest", "edge-gateway", "quota-enforcer", "billing-reconciler",
    "session-broker", "artifact-store", "telemetry-router", "policy-engine",
    "token-mint", "audit-archiver", "webhook-dispatcher", "catalog-indexer",
    "settlement-core", "risk-scorer", "search-aggregator", "notification-hub",
    "tenant-registry", "model-router", "cache-coordinator", "schema-validator",
]
_TEAMS = [
    "Platform Reliability", "Core Storage", "Identity & Access", "Payments Infra",
    "Enterprise Compliance", "Applied ML Systems", "Developer Experience",
    "Edge Networking", "Data Governance", "Cloud Security",
]
_AUTHORS = [
    "M. Alvarez", "K. Patel", "R. Lindqvist", "T. Nakamura", "S. Okafor",
    "D. Chen", "E. Kowalski", "A. Haddad", "L. Moreau", "J. Gallagher",
    "N. Subramanian", "C. Rossi", "P. Mensah", "H. Lindholm", "V. Petrov",
]
_PROTOCOLS = ["gRPC/HTTP2", "mTLS-1.3", "Kafka-v3", "OAuth2-PKCE", "QUIC", "AMQP-1.0"]
_INCIDENT_CAUSES = [
    "connection pool exhaustion during regional failover",
    "stale DNS TTL caching after blue-green cutover",
    "unbounded retry amplification under transient 503 bursts",
    "clock skew between leader lease renewals and Raft snapshots",
    "memory fragmentation in zero-copy decompression buffers",
    "schema registry timeout during rolling canary promotion",
    "lock contention on partitioned sequence counters",
    "certificate rotation race condition on secondary ingress nodes",
]
_FINANCIAL_DRIVERS = [
    "enterprise multi-year seat expansion in EMEA",
    "cloud egress optimization and reserved compute commitments",
    "deferred implementation revenue recognized upon milestone sign-off",
    "foreign-exchange headwinds across EUR and JPY denominated billings",
    "higher professional-services utilization during Q4 enterprise migrations",
    "hardware depreciation schedule adjustments on dedicated inference clusters",
]
_LEGAL_TOPICS = [
    "data processing subprocessor notification timelines",
    "mutual indemnification carve-outs for intellectual property claims",
    "service level credit calculation windows and exclusions",
    "cross-border transfer mechanisms under standard contractual clauses",
    "audit rights scope, advance written notice, and confidentiality obligations",
    "limitation of liability super-caps for gross negligence and data breaches",
]


@dataclass
class InsertionPoint:
    """A snippet to place at a specific fractional depth (0.0 to 1.0) in the haystack."""

    depth: float
    text: str
    label: str = ""


class HaystackBuilder:
    """Constructs realistic, non-repetitive haystacks up to 4M tokens with exact needle placement."""

    def __init__(self, seed: int = 42, real_corpus_dir: Path | None = None) -> None:
        self.seed = seed
        self.real_corpus_dir = real_corpus_dir
        self._real_chunks: list[str] = []
        if real_corpus_dir and real_corpus_dir.exists():
            self._load_real_background_chunks(real_corpus_dir)

    def _load_real_background_chunks(self, root: Path, max_mb: int = 20) -> None:
        """Optionally harvest real fetched text files to mix into the background haystack."""
        collected_bytes = 0
        limit_bytes = max_mb * 1024 * 1024
        for ext in ("*.txt", "*.md", "*.py"):
            for path in sorted(root.rglob(ext)):
                if collected_bytes >= limit_bytes:
                    return
                try:
                    raw = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(raw) < 400:
                    continue
                # Split into ~2KB paragraphs so needle insertion remains granular
                for start in range(0, len(raw), 2400):
                    chunk = raw[start : start + 2400].strip()
                    if len(chunk) >= 300:
                        self._real_chunks.append(
                            f"[ARCHIVE SOURCE: {path.name} offset={start}]\n{chunk}\n"
                        )
                        collected_bytes += len(chunk)
                        if collected_bytes >= limit_bytes:
                            return

    def _generate_doc(self, doc_idx: int, rng: random.Random) -> str:
        """Generate one unique, high-entropy realistic enterprise/engineering document (~350-500 tokens)."""
        kind = doc_idx % 4
        year = 2022 + (doc_idx % 5)
        month = 1 + ((doc_idx * 7) % 12)
        day = 1 + ((doc_idx * 13) % 28)
        date_str = f"{year:04d}-{month:02d}-{day:02d}"
        svc = _SERVICES[rng.randrange(len(_SERVICES))]
        svc2 = _SERVICES[rng.randrange(len(_SERVICES))]
        region = _REGIONS[rng.randrange(len(_REGIONS))]
        team = _TEAMS[rng.randrange(len(_TEAMS))]
        author = _AUTHORS[rng.randrange(len(_AUTHORS))]
        proto = _PROTOCOLS[rng.randrange(len(_PROTOCOLS))]
        ticket = f"ENG-{10000 + doc_idx * 3 + rng.randrange(3)}"

        if kind == 0:
            cause = _INCIDENT_CAUSES[rng.randrange(len(_INCIDENT_CAUSES))]
            p99_before = rng.randint(45, 180)
            p99_after = p99_before + rng.randint(220, 1400)
            err_pct = round(rng.uniform(0.4, 9.8), 2)
            dur_min = rng.randint(6, 94)
            return (
                f"=== DOCUMENT {doc_idx:05d} | POSTMORTEM {ticket} | {date_str} ===\n"
                f"Service: {svc} (downstream: {svc2}) | Region: {region} | Owner: {team} ({author})\n"
                f"Summary: During the {date_str} release window, {svc} experienced elevated tail latency "
                f"(p99 rose from {p99_before}ms to {p99_after}ms) and {err_pct}% HTTP 5xx responses over "
                f"{dur_min} minutes. Root-cause investigation traced the regression to {cause} on the "
                f"{proto} transport layer. Automated circuit breakers shed {rng.randint(120, 4800)} rps "
                f"while preserving write durability across {rng.randint(3, 12)} replica shards.\n"
                f"Mitigation & Follow-up:\n"
                f"- Rolled back deployment sha-{rng.randrange(16**7):07x} to prior healthy revision.\n"
                f"- Added synthetic canary probe checking p99 < {p99_before + 35}ms across {region}.\n"
                f"- Updated runbook section {rng.randint(2, 19)}.{rng.randint(1, 8)} with drain thresholds "
                f"of {rng.randint(200, 900)} concurrent streams and backoff jitter {rng.randint(50, 400)}ms.\n\n"
            )

        if kind == 1:
            qtr = 1 + (doc_idx % 4)
            rev = round(rng.uniform(14.2, 412.8), 1)
            margin = round(rng.uniform(54.0, 81.5), 1)
            yoy = round(rng.uniform(-4.5, 38.2), 1)
            driver = _FINANCIAL_DRIVERS[rng.randrange(len(_FINANCIAL_DRIVERS))]
            unit = f"BU-{100 + (doc_idx % 899)}"
            return (
                f"=== DOCUMENT {doc_idx:05d} | QUARTERLY VARIANCE MEMO {unit} | FY{year} Q{qtr} ===\n"
                f"Prepared by: {author} ({team}) | Date: {date_str} | Cost Center: CC-{rng.randint(2000, 9999)}\n"
                f"Operating Review: Business unit {unit} reported segment revenue of ${rev}M "
                f"({yoy:+.1f}% YoY) with non-GAAP gross margin of {margin}%. Primary variance driver was "
                f"{driver}. Infrastructure spend attributed to {svc} in {region} totaled "
                f"${round(rng.uniform(0.4, 8.9), 2)}M, reflecting {rng.randint(18, 92)}% committed-use "
                f"coverage and average unit cost of ${round(rng.uniform(0.012, 0.089), 4)} per 1K requests.\n"
                f"Action Items: Treasury and FinOps to reconcile accrual schedule #{rng.randint(400, 999)} "
                f"prior to close on {date_str}; capex forecast held at ${round(rng.uniform(2.1, 29.5), 1)}M.\n\n"
            )

        if kind == 2:
            topic = _LEGAL_TOPICS[rng.randrange(len(_LEGAL_TOPICS))]
            counterparty = f"Vendor-{1000 + doc_idx:04d} Holdings LLC"
            notice_days = rng.choice([15, 30, 45, 60, 120])
            cap_months = rng.choice([6, 12, 18, 24])
            return (
                f"=== DOCUMENT {doc_idx:05d} | COMPLIANCE & COUNSEL NOTE | {date_str} ===\n"
                f"Matter: Review of {counterparty} | Reviewer: {author} ({team}) | Ref: LEG-{doc_idx:05d}\n"
                f"Analysis: Outside counsel reviewed redlines covering {topic}. Standard commercial fallback "
                f"retains a {notice_days}-day written notice window for material changes and caps aggregate "
                f"general liability at {cap_months} months of trailing fees paid under the applicable order form. "
                f"Security addendum aligns with SOC 2 Type II and ISO 27001 controls for workloads hosted in "
                f"{region} processing telemetry from {svc}.\n"
                f"Disposition: Cleared for procurement sign-off subject to archival in repository folder "
                f"CLM-{year}-{rng.randint(100, 999)}; no policy exception required.\n\n"
            )

        # kind == 3: Architecture RFC & Configuration Review
        rfc_id = f"RFC-{2000 + doc_idx}"
        shard_count = rng.choice([8, 16, 32, 64, 128])
        ttl_sec = rng.choice([60, 180, 300, 900, 1800, 3600])
        return (
            f"=== DOCUMENT {doc_idx:05d} | ARCHITECTURE {rfc_id} | {date_str} ===\n"
            f"Author: {author} ({team}) | Target Services: {svc}, {svc2} | Protocol: {proto}\n"
            f"Proposal: Migrate {svc} state partitioning from single-writer storage to {shard_count} "
            f"consistent-hash buckets in {region}. Read-through caches will enforce a {ttl_sec}s TTL "
            f"with negative caching disabled for authZ decisions. Benchmarks on staging cluster "
            f"stg-{rng.randint(10, 99)} measured throughput of {rng.randint(4200, 38500)} ops/s at "
            f"{rng.randint(35, 78)}% CPU utilization and p95 latency of {rng.randint(8, 64)}ms.\n"
            f"Migration Plan: Phase 1 dual-write shadow traffic (2 weeks); Phase 2 parity diff audit "
            f"requiring <0.001% divergence across {rng.randint(1, 9)}M sampled keys; Phase 3 cutover.\n\n"
        )

    def build(
        self,
        target_tokens: int,
        insertions: list[InsertionPoint],
        mix_real_ratio: float = 0.25,
    ) -> tuple[str, dict[str, int]]:
        """Assemble a `target_tokens` haystack with `insertions` placed at exact fractional depths.

        Returns `(full_text, metadata_dict)` including actual estimated tokens and document count.
        """
        rng = random.Random(self.seed + target_tokens)
        reserved_tokens = sum(fast_estimate_tokens(ins.text) for ins in insertions)
        bg_target = max(1_000, target_tokens - reserved_tokens)

        # Generate background blocks until cumulative token estimate meets bg_target
        blocks: list[str] = []
        cum_tokens: list[int] = []
        total_bg = 0
        doc_idx = 0
        real_idx = 0

        while total_bg < bg_target:
            use_real = (
                bool(self._real_chunks)
                and mix_real_ratio > 0
                and rng.random() < mix_real_ratio
            )
            if use_real:
                block = self._real_chunks[real_idx % len(self._real_chunks)]
                real_idx += 1
            else:
                block = self._generate_doc(doc_idx, rng)
                doc_idx += 1
            btok = fast_estimate_tokens(block)
            blocks.append(block)
            total_bg += btok
            cum_tokens.append(total_bg)

        # Map each insertion depth -> block index in O(N)
        sorted_ins = sorted(insertions, key=lambda x: max(0.0, min(1.0, x.depth)))
        buckets: dict[int, list[str]] = {}
        n_blocks = len(blocks)
        for ins in sorted_ins:
            clamped = max(0.0, min(1.0, ins.depth))
            target_tok_pos = int(clamped * total_bg)
            # Binary search cum_tokens for exact token-depth placement
            lo, hi = 0, n_blocks - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_tokens[mid] < target_tok_pos:
                    lo = mid + 1
                else:
                    hi = mid
            buckets.setdefault(lo, []).append(ins.text)

        out_parts: list[str] = []
        for idx, block in enumerate(blocks):
            if idx in buckets:
                for snippet in buckets[idx]:
                    out_parts.append(snippet)
                    if not snippet.endswith("\n"):
                        out_parts.append("\n\n")
            out_parts.append(block)

        full_text = "".join(out_parts)
        return full_text, {
            "background_docs": doc_idx,
            "real_chunks_mixed": real_idx,
            "estimated_tokens": fast_estimate_tokens(full_text),
            "insertions_count": len(insertions),
        }
