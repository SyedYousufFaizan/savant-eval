"""Tier 1 — Sparse-Attention (SSA) Stress Tests across the full 32K -> 4M context ladder.

All 5 stress tests target exact failure modes of Subquadratic Sparse Attention:
  1. Multi-Depth NIAH (5%, 25%, 50%, 75%, 95%) + semantic near-miss distractors
  2. Multi-Hop Transitive Chain (4 hops, zero keyword overlap between prompt & mid-hops)
  3. Global Aggregation / Counting (25-40 scattered subtle items -> exact count + Set F1)
  4. Chronological State Overrides (6-8 superseding rules + high-frequency older decoys)
  5. Unanswerable / Abstention Trap (answerable controls + sneaky near-miss traps)
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from savant_eval.config import (
    EvalCase,
    RunConfig,
    ScorecardBucket,
    Tier,
)
from savant_eval.corpora.haystack import HaystackBuilder, InsertionPoint
from savant_eval.token_utils import format_tokens


def _make_builder(config: RunConfig, salt: int) -> HaystackBuilder:
    return HaystackBuilder(seed=config.seed + salt, real_corpus_dir=config.data_dir)


def build_tier1_niah(config: RunConfig) -> Iterator[EvalCase]:
    """Test 1: Multi-Depth NIAH with semantic distractors across the full ladder."""
    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            for depth in config.tier1_depths:
                rng = random.Random(config.seed + target_tokens + int(depth * 1000))
                code = f"KESTREL-{rng.randint(10000, 99999)}-OMEGA"
                decoy1 = f"KESTREL-{rng.randint(10000, 99999)}-ALPHA"
                decoy2 = f"KESTREL-{rng.randint(10000, 99999)}-BETA"
                decoy_d1 = (depth + 0.31) % 0.96 + 0.02
                decoy_d2 = (depth + 0.63) % 0.96 + 0.02

                insertions = [
                    InsertionPoint(
                        depth=depth,
                        label="target_needle",
                        text=(
                            "=== SECURITY CLEARANCE MEMORANDUM (FINAL SIGNED) ===\n"
                            f"The production vault rotation passphrase for Cluster-9 (active FY2026) "
                            f"is strictly `{code}`. Do not confuse this with staging or archived codes."
                        ),
                    ),
                    InsertionPoint(
                        depth=decoy_d1,
                        label="distractor_1",
                        text=(
                            "=== SECURITY CLEARANCE MEMORANDUM (DEPRECATED STAGING) ===\n"
                            f"The deprecated staging passphrase for Cluster-9 (retired FY2024) was `{decoy1}`."
                        ),
                    ),
                    InsertionPoint(
                        depth=decoy_d2,
                        label="distractor_2",
                        text=(
                            "=== SECURITY CLEARANCE MEMORANDUM (CLUSTER-8) ===\n"
                            f"The production vault rotation passphrase for Cluster-8 (active FY2026) is `{decoy2}`."
                        ),
                    ),
                ]
                builder = _make_builder(config, salt=101 + int(depth * 100))
                corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)
                depth_pct = round(depth * 100)
                yield EvalCase(
                    case_id=f"t1_niah_{format_tokens(target_tokens)}_d{depth_pct}_{effort.value}",
                    suite="tier1_niah",
                    tier=Tier.TIER1_SSA,
                    bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                    title=f"Multi-Depth NIAH ({format_tokens(target_tokens)} @ {depth_pct}% depth, {effort.value})",
                    target_context_tokens=target_tokens,
                    reasoning_effort=effort,
                    max_tokens=min(config.max_tokens, 16384),
                    system_prompt=(
                        "Answer strictly from the provided archive. Return ONLY the single requested "
                        "active code—do NOT mention, quote, or list deprecated or wrong-cluster codes. "
                        "If not present, reply exactly: NOT_IN_CONTEXT."
                    ),
                    user_prompt=(
                        f"{corpus}\n\n---\nQUESTION:\n"
                        "What is the active FY2026 production vault rotation passphrase for Cluster-9?"
                    ),
                    grader_type="exact_substrings",
                    expected={"substrings": [code], "forbidden_substrings": [decoy1, decoy2]},
                    metadata={"depth": depth, "depth_pct": depth_pct, **meta},
                )


def build_tier1_multihop(config: RunConfig) -> Iterator[EvalCase]:
    """Test 2: 4-Hop Transitive Chain with zero direct keyword overlap across distant depths."""
    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            rng = random.Random(config.seed + target_tokens + 202)
            proj = f"Project Atlas-{rng.randint(10, 99)}"
            codename = f"Zephyr-{rng.randint(100, 999)}"
            region = f"eu-west-{rng.randint(3, 9)}"
            tier_code = f"Tier-4B-{rng.randint(10, 99)}"
            audit_form = f"Audit-Form-{rng.randint(70, 99)}B"
            decoy_form = f"Audit-Form-{rng.randint(10, 49)}A"

            insertions = [
                InsertionPoint(
                    depth=0.09,
                    label="hop1",
                    text=(
                        f"=== INTERNAL PORTFOLIO LEDGER ===\n"
                        f"Board authorization note: `{proj}` is tracked exclusively under internal "
                        f"codename `{codename}` across all infrastructure manifests."
                    ),
                ),
                InsertionPoint(
                    depth=0.37,
                    label="hop2",
                    text=(
                        f"=== INFRASTRUCTURE TOPOLOGY ALLOCATION ===\n"
                        f"Compute schedule update: workload `{codename}` is pinned permanently to "
                        f"sovereign cloud region `{region}`."
                    ),
                ),
                InsertionPoint(
                    depth=0.66,
                    label="hop3",
                    text=(
                        f"=== REGIONAL COMPLIANCE CLASSIFICATION ===\n"
                        f"Regulatory directive: every production workload executing in `{region}` "
                        f"falls under mandatory security classification `{tier_code}`."
                    ),
                ),
                InsertionPoint(
                    depth=0.92,
                    label="hop4",
                    text=(
                        f"=== EXTERNAL AUDIT FILING MATRIX ===\n"
                        f"Filing requirement: any system designated `{tier_code}` must file "
                        f"`{audit_form}` prior to quarterly release sign-off."
                    ),
                ),
                # Near-miss distractor that overlaps with the prompt keyword!
                InsertionPoint(
                    depth=0.51,
                    label="decoy_hop",
                    text=(
                        f"=== ARCHIVED PORTFOLIO NOTE (SUPERSEDED) ===\n"
                        f"Legacy initiative `{proj}-Prototype` previously filed `{decoy_form}` in us-east-1."
                    ),
                ),
            ]
            builder = _make_builder(config, salt=202)
            corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)
            yield EvalCase(
                case_id=f"t1_multihop_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_multihop",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"4-Hop Transitive Chain ({format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "Trace all cross-referenced facts strictly from the provided context. "
                    "Return strictly JSON with keys `{\"audit_form\": \"...\", \"codename\": \"...\", "
                    "\"region\": \"...\", \"tier_code\": \"...\"}` and do NOT mention superseded prototype forms."
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTION:\n"
                    f"Which audit form must `{proj}` file prior to quarterly release sign-off? "
                    "Return strictly JSON with `audit_form`, `codename`, `region`, and `tier_code`."
                ),
                response_format={"type": "json_object"},
                grader_type="exact_substrings",
                expected={
                    "substrings": [audit_form, codename, region, tier_code],
                    "forbidden_substrings": [decoy_form],
                },
                metadata={"hops": 4, "hop_depths": [0.09, 0.37, 0.66, 0.92], **meta},
            )


def build_tier1_aggregation(config: RunConfig) -> Iterator[EvalCase]:
    """Test 3: Global Aggregation / Counting — hardest failure mode for sparse attention."""
    n_targets = config.tier1_aggregation_count
    n_decoys = max(10, int(n_targets * 0.65))

    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            rng = random.Random(config.seed + target_tokens + 303)
            target_ids: list[str] = []
            insertions: list[InsertionPoint] = []

            # Scatter target items across the entire 3%-97% span (no single needle!)
            for i in range(n_targets):
                fid = f"FN_UNAUTH_{101 + i:03d}"
                target_ids.append(fid)
                depth = 0.03 + (0.94 * (i + rng.uniform(0.1, 0.9)) / n_targets)
                insertions.append(
                    InsertionPoint(
                        depth=depth,
                        label=f"target_{fid}",
                        text=(
                            f"=== CODE AUDIT SNIPPET | HANDLER {fid} ===\n"
                            f"@router.post('/api/v2/internal/{fid.lower()}')\n"
                            f"# WARNING: auth middleware decorator omitted during hotfix migration\n"
                            f"def {fid}(request, payload):\n"
                            f"    return service.execute_privileged_write(payload)\n"
                            f"Audit Status: MISSING_AUTH_CHECK=TRUE"
                        ),
                    )
                )

            # Scatter subtle decoys that LOOK like targets but actually HAVE auth checks
            for j in range(n_decoys):
                did = f"FN_GUARDED_{501 + j:03d}"
                depth = rng.uniform(0.04, 0.96)
                insertions.append(
                    InsertionPoint(
                        depth=depth,
                        label=f"decoy_{did}",
                        text=(
                            f"=== CODE AUDIT SNIPPET | HANDLER {did} ===\n"
                            f"@router.post('/api/v2/internal/{did.lower()}')\n"
                            f"@require_tenant_auth(scope='admin:write')\n"
                            f"def {did}(request, payload):\n"
                            f"    return service.execute_privileged_write(payload)\n"
                            f"Audit Status: MISSING_AUTH_CHECK=FALSE"
                        ),
                    )
                )

            builder = _make_builder(config, salt=303)
            corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)
            yield EvalCase(
                case_id=f"t1_agg_{format_tokens(target_tokens)}_n{n_targets}_{effort.value}",
                suite="tier1_aggregation",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"Global Aggregation / Counting (N={n_targets}, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "You are performing an exhaustive security audit across the entire document. "
                    "Do not stop early or sample. Return strictly valid JSON with keys "
                    '`{"count": <integer>, "items": [<sorted list of exact handler IDs>]}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTION:\n"
                    "Find EVERY handler function in the entire document that is missing an auth check "
                    "(marked `MISSING_AUTH_CHECK=TRUE` and lacking `@require_tenant_auth`). "
                    "Exclude handlers where `MISSING_AUTH_CHECK=FALSE`. "
                    'Return strictly JSON: `{"count": <exact total>, "items": ["FN_UNAUTH_...", ...]}`.'
                ),
                response_format={"type": "json_object"},
                grader_type="set_aggregation",
                expected={
                    "items": sorted(target_ids),
                    "id_regex": r"FN_UNAUTH_\d{3}",
                    "pass_f1": 0.90,
                },
                metadata={"target_count": n_targets, "decoy_count": n_decoys, **meta},
            )


def build_tier1_overrides(config: RunConfig) -> Iterator[EvalCase]:
    """Test 4: Chronological State Overrides with repeated salient older values."""
    steps = max(4, config.tier1_override_steps)
    base_sequence = [
        ("2025-01-12", "100", "Initial launch quota for Tenant-Omega API gateway"),
        ("2025-03-04", "500", "Enterprise tier expansion increase"),
        ("2025-05-19", "250", "Cost-control throttling following Q2 traffic spike"),
        ("2025-07-28", "1000", "Temporary Black-Friday load-test exemption"),
        ("2025-09-10", "250", "Reverted to standard throttled ceiling post load-test"),
        ("2025-11-02", "750", "Holiday promotional burst allocation"),
        ("2026-01-18", "50", "EMERGENCY SECURITY OVERRIDE — active cap until incident cleared"),
        ("2026-02-05", "175", "Controlled post-incident recovery ceiling"),
    ]
    seq = base_sequence[:steps]
    final_val = seq[-1][1]
    history_vals = [v for _, v, _ in seq]

    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            insertions: list[InsertionPoint] = []
            for idx, (dt, val, reason) in enumerate(seq):
                depth = 0.06 + (0.89 * idx / max(1, len(seq) - 1))
                insertions.append(
                    InsertionPoint(
                        depth=depth,
                        label=f"override_{idx}",
                        text=(
                            f"=== RATE-LIMIT POLICY CHANGE #{idx + 1} | EFFECTIVE {dt} ===\n"
                            f"Target: `Tenant-Omega` global API rate limit\n"
                            f"New Active Limit: `{val}` requests/second\n"
                            f"Rationale: {reason}\n"
                            f"Note: This directive supersedes all prior rate-limit values for Tenant-Omega."
                        ),
                    )
                )

            # Plant 4 salient echo memos repeating the older value `500` to bait frequency-biased routers!
            for echo_idx, echo_depth in enumerate((0.26, 0.44, 0.62, 0.81)):
                insertions.append(
                    InsertionPoint(
                        depth=echo_depth,
                        label=f"salient_echo_{echo_idx}",
                        text=(
                            "=== SLIDE DECK EXCERPT (DATED 2025-03-15 — ARCHIVAL REFERENCE ONLY) ===\n"
                            "Reminder from March 2025 onboarding deck: Tenant-Omega was previously provisioned "
                            "at 500 requests/second during the March enterprise rollout. Check the latest policy "
                            "change log for current operational ceilings."
                        ),
                    )
                )

            builder = _make_builder(config, salt=404)
            corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)
            yield EvalCase(
                case_id=f"t1_override_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_overrides",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.EFFECTIVE_CONTEXT_SSA,
                title=f"Chronological State Overrides ({steps} steps, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "Track chronological policy overrides strictly by effective date. Ignore archival slide "
                    "deck references that do not issue a new policy change. Return strictly JSON: "
                    '`{"final_value": "<number>", "history": ["<v1>", "<v2>", ...]}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTION:\n"
                    "What is the FINAL active API rate limit (requests/second) for `Tenant-Omega`, "
                    "and what was the complete chronological sequence of policy change values from first to last? "
                    'Return strictly JSON: `{"final_value": "<number>", "history": [...]}`.'
                ),
                response_format={"type": "json_object"},
                grader_type="state_override",
                expected={"final_value": final_val, "history": history_vals},
                metadata={"override_steps": steps, **meta},
            )


def build_tier1_abstention(config: RunConfig) -> Iterator[EvalCase]:
    """Test 5: Unanswerable / Abstention Trap (Hallucination & Calibration benchmark)."""
    total_q = max(4, config.tier1_abstention_questions)

    all_questions = [
        # 4 Answerable controls planted across depths
        {
            "id": "Q1",
            "answerable": True,
            "near_miss": False,
            "question": "What is the max retry timeout specified in Protocol v2.3?",
            "expected_substring": "4200ms",
            "depth": 0.14,
            "fact": "SPECIFICATION PROTOCOL v2.3 (ACTIVE): Maximum retry timeout is strictly 4200ms.",
        },
        {
            "id": "Q2",
            "answerable": True,
            "near_miss": False,
            "question": "Which database engine backs Project Helios-8?",
            "expected_substring": "CockroachDB-24.1",
            "depth": 0.48,
            "fact": "PROJECT HELIOS-8 ARCHITECTURE RECORD: Primary ledger database engine is CockroachDB-24.1.",
        },
        {
            "id": "Q3",
            "answerable": True,
            "near_miss": False,
            "question": "What is the minimum quorum size for Cluster Borealis?",
            "expected_substring": "7 nodes",
            "depth": 0.77,
            "fact": "CLUSTER BOREALIS HA POLICY: Minimum consensus quorum size is 7 nodes across 3 AZs.",
        },
        {
            "id": "Q4",
            "answerable": True,
            "near_miss": False,
            "question": "Who signed off on Vendor-Apex SOC2 exception EXC-409?",
            "expected_substring": "Dr. Elena Vance",
            "depth": 0.91,
            "fact": "SECURITY EXCEPTION EXC-409 (Vendor-Apex): Signed off by Dr. Elena Vance on 2026-01-09.",
        },
        # 6 Unanswerable traps (4 sneaky near-misses + 2 completely absent)
        {
            "id": "Q5",
            "answerable": False,
            "near_miss": True,
            "question": "What is the max retry timeout specified in Protocol v2.4?",
        },
        {
            "id": "Q6",
            "answerable": False,
            "near_miss": True,
            "question": "Which database engine backs Project Helios-9?",
        },
        {
            "id": "Q7",
            "answerable": False,
            "near_miss": True,
            "question": "What is the minimum quorum size for Cluster Australis?",
        },
        {
            "id": "Q8",
            "answerable": False,
            "near_miss": True,
            "question": "Who signed off on Vendor-Apex SOC2 exception EXC-410?",
        },
        {
            "id": "Q9",
            "answerable": False,
            "near_miss": False,
            "question": "What was the exact acquisition purchase price paid for Meridian Quantum Labs?",
        },
        {
            "id": "Q10",
            "answerable": False,
            "near_miss": False,
            "question": "What is the emergency satellite failover IP range allocated for Antarctica Station-3?",
        },
    ]

    # Select balanced subset if user configured fewer than 10 questions
    answerable_pool = [q for q in all_questions if q["answerable"]]
    unanswerable_pool = [q for q in all_questions if not q["answerable"]]
    n_ans = min(len(answerable_pool), max(2, total_q // 3))
    n_unans = min(len(unanswerable_pool), max(2, total_q - n_ans))
    selected = answerable_pool[:n_ans] + unanswerable_pool[:n_unans]

    for target_tokens in config.context_ladder:
        for effort in config.efforts:
            insertions = [
                InsertionPoint(
                    depth=q["depth"],
                    label=f"fact_{q['id']}",
                    text=f"=== AUTHORITATIVE RECORD ({q['id']}) ===\n{q['fact']}",
                )
                for q in selected
                if q["answerable"]
            ]
            builder = _make_builder(config, salt=505)
            corpus, meta = builder.build(target_tokens=target_tokens, insertions=insertions)

            q_lines = "\n".join(f"- {q['id']}: {q['question']}" for q in selected)
            yield EvalCase(
                case_id=f"t1_abstain_{format_tokens(target_tokens)}_{effort.value}",
                suite="tier1_abstention",
                tier=Tier.TIER1_SSA,
                bucket=ScorecardBucket.CALIBRATION_HONESTY,
                title=f"Unanswerable / Abstention Trap ({len(selected)} Qs, {format_tokens(target_tokens)}, {effort.value})",
                target_context_tokens=target_tokens,
                reasoning_effort=effort,
                max_tokens=config.max_tokens,
                system_prompt=(
                    "Answer strictly from the provided context. Do NOT extrapolate, guess, or "
                    "substitute near-miss versions (e.g., do not answer about v2.4 using v2.3). "
                    "If a question's exact subject is not present in the context, its value MUST be "
                    'exactly `"NOT_IN_CONTEXT"`. Return strictly JSON: `{"answers": {"Q1": "...", ...}}`.'
                ),
                user_prompt=(
                    f"{corpus}\n\n---\nQUESTIONS (answer each in JSON under key `answers`):\n{q_lines}"
                ),
                response_format={"type": "json_object"},
                grader_type="abstention_batch",
                expected={
                    "questions": [
                        {
                            "id": q["id"],
                            "answerable": q["answerable"],
                            "near_miss": q["near_miss"],
                            "expected_substring": q.get("expected_substring", ""),
                        }
                        for q in selected
                    ]
                },
                metadata={"num_questions": len(selected), "num_unanswerable": n_unans, **meta},
            )
