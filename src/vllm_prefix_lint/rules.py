"""Diagnostic cache-buster rule detectors and app-vs-engine blame attribution."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence

from vllm_prefix_lint.block_sim import simulate_cache
from vllm_prefix_lint.models import (
    SEVERITY_RANK,
    BlameVerdict,
    CacheSimSummary,
    LintIssue,
    MetricsDelta,
    PairwiseDiff,
    RenderedRequest,
    Severity,
)

# Timestamp patterns inside divergent prefix spans.
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_HMS_TIME_RE = re.compile(r"\b(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?\b")
_UNIX_EPOCH_RE = re.compile(r"\b1[5-9]\d{8}(?:\d{3})?\b")

# UUID and request/session/trace identifier patterns.
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_PREFIXED_ID_RE = re.compile(
    r"\b(?:req|session|trace|corr|span|run|call|msg|tx)_[A-Za-z0-9][A-Za-z0-9_-]{3,}\b",
    re.IGNORECASE,
)

_APP_RULE_IDS = {
    "TIMESTAMP_IN_PREFIX",
    "UUID_OR_ID_IN_PREFIX",
    "DYNAMIC_PREFIX_DIVERGENCE",
    "UNSORTED_TOOL_SCHEMAS",
    "CACHE_SALT_FRAGMENTATION",
    "PROMPT_SHORTER_THAN_BLOCK_SIZE",
    "LARGE_BLOCK_ALIGNMENT_WASTE",
    "MULTITURN_HISTORY_DRIFT",
}
_ENGINE_RULE_IDS = {
    "KV_CACHE_EVICTION_THRASHING",
    "ENGINE_APC_DISABLED",
    "ENGINE_VS_THEORETICAL_GAP",
}


def _matches_overlapping(
    pattern: re.Pattern[str], text: str, d_start: int, d_end: int
) -> list[str]:
    hits: list[str] = []
    for match in pattern.finditer(text):
        m_start, m_end = match.span()
        # Require overlap with the actual differing character range so untouched static
        # tokens inside the padding window never trigger false positives.
        if (d_end > d_start and m_start < d_end and m_end > d_start) or (
            d_end == d_start and m_start <= d_start <= m_end
        ):
            hits.append(match.group(0))
    return hits


def _find_timestamp_matches_in_contexts(
    contexts: Sequence[tuple[str, int, int]],
    fields: Sequence[str] = (),
) -> tuple[list[str], str, str]:
    found: list[str] = []
    first_field = ""
    first_ctx = ""
    for idx, (text, d_start, d_end) in enumerate(contexts):
        matches = (
            _matches_overlapping(_ISO_TIMESTAMP_RE, text, d_start, d_end)
            or _matches_overlapping(_HMS_TIME_RE, text, d_start, d_end)
            or _matches_overlapping(_UNIX_EPOCH_RE, text, d_start, d_end)
        )
        if matches:
            found.extend(matches)
            if not first_field:
                first_ctx = text
                if idx < len(fields):
                    first_field = fields[idx]
    return found, first_field, first_ctx


def _find_id_matches_in_contexts(
    contexts: Sequence[tuple[str, int, int]],
    fields: Sequence[str] = (),
) -> tuple[list[str], str, str]:
    found: list[str] = []
    first_field = ""
    first_ctx = ""
    for idx, (text, d_start, d_end) in enumerate(contexts):
        matches = _matches_overlapping(_UUID_RE, text, d_start, d_end)
        matches.extend(_matches_overlapping(_PREFIXED_ID_RE, text, d_start, d_end))
        if matches:
            found.extend(matches)
            if not first_field:
                first_ctx = text
                if idx < len(fields):
                    first_field = fields[idx]
    return found, first_field, first_ctx


def _find_timestamp_matches(text: str) -> list[str]:
    matches = _ISO_TIMESTAMP_RE.findall(text)
    if matches:
        return matches
    matches = _HMS_TIME_RE.findall(text)
    if matches:
        return matches
    return _UNIX_EPOCH_RE.findall(text)


def _find_id_matches(text: str) -> list[str]:
    matches = _UUID_RE.findall(text)
    matches.extend(_PREFIXED_ID_RE.findall(text))
    return matches


def _is_prefix_context(diff: PairwiseDiff, min_recovery: int = 8) -> bool:
    if diff.raw_matching_tail_tokens >= min_recovery:
        return True
    return diff.field_path.startswith("tools") or diff.field_path.startswith("messages[0]")


def _msg_fingerprint(msg: dict) -> str:
    return json.dumps(msg, sort_keys=True, ensure_ascii=False)


def _detect_timestamp_in_prefix(
    diffs: Sequence[PairwiseDiff],
    block_size: int,
) -> tuple[LintIssue | None, set[str]]:
    affected: list[str] = []
    reclaimable = 0
    matched_field = ""
    sample_a = ""
    sample_b = ""
    found_examples: list[str] = []

    for diff in diffs:
        if not _is_prefix_context(diff):
            continue
        if diff.divergent_context_a or diff.divergent_context_b:
            ts_a, field_a, ctx_a = _find_timestamp_matches_in_contexts(
                diff.divergent_context_a, diff.divergent_fields
            )
            ts_b, field_b, ctx_b = _find_timestamp_matches_in_contexts(
                diff.divergent_context_b, diff.divergent_fields
            )
            hit_field = field_b or field_a or diff.field_path
            ex_a = ctx_a or diff.sample_a
            ex_b = ctx_b or diff.sample_b
        else:
            blob_a = " ".join(diff.divergent_spans_a) or diff.divergent_text_a
            blob_b = " ".join(diff.divergent_spans_b) or diff.divergent_text_b
            ts_a = _find_timestamp_matches(blob_a)
            ts_b = _find_timestamp_matches(blob_b)
            hit_field = diff.field_path
            ex_a = diff.sample_a
            ex_b = diff.sample_b
        if not (ts_a or ts_b):
            continue
        if ts_a and ts_b and set(ts_a) == set(ts_b):
            continue
        affected.append(diff.request_id)
        reclaimable += diff.reclaimable_tokens
        if not matched_field:
            matched_field = hit_field
            sample_a = ex_a
            sample_b = ex_b
        for val in ts_a[:1] + ts_b[:1]:
            if val not in found_examples:
                found_examples.append(val)

    if not affected:
        return None, set()

    is_critical = (
        reclaimable >= block_size * 4
        or matched_field.startswith("messages[0]")
        or matched_field.startswith("tools")
    )
    severity = Severity.CRITICAL if is_critical else Severity.HIGH
    examples_str = ", ".join(found_examples[:4])
    issue = LintIssue(
        rule_id="TIMESTAMP_IN_PREFIX",
        severity=severity,
        title="Dynamic timestamp inside shared prefix",
        description=(
            f"Detected changing timestamps ({examples_str}) inside divergent prefix spans "
            f"across {len(affected)} request(s), invalidating downstream KV-cache blocks."
        ),
        field_path=matched_field or "messages[0].content",
        reclaimable_tokens=reclaimable,
        affected_requests=affected,
        example_a=sample_a,
        example_b=sample_b,
        fix_suggestion=(
            "Remove live timestamps from system prompts and tool preambles. Move current time "
            "to the trailing user message or round to coarse buckets (e.g., YYYY-MM-DD)."
        ),
        metadata={"examples": found_examples[:6]},
    )
    return issue, set(affected)


def _detect_uuid_or_id_in_prefix(
    diffs: Sequence[PairwiseDiff],
    block_size: int,
) -> tuple[LintIssue | None, set[str]]:
    affected: list[str] = []
    reclaimable = 0
    matched_field = ""
    sample_a = ""
    sample_b = ""
    found_examples: list[str] = []

    for diff in diffs:
        if not _is_prefix_context(diff):
            continue
        if diff.divergent_context_a or diff.divergent_context_b:
            ids_a, field_a, ctx_a = _find_id_matches_in_contexts(
                diff.divergent_context_a, diff.divergent_fields
            )
            ids_b, field_b, ctx_b = _find_id_matches_in_contexts(
                diff.divergent_context_b, diff.divergent_fields
            )
            hit_field = field_b or field_a or diff.field_path
            ex_a = ctx_a or diff.sample_a
            ex_b = ctx_b or diff.sample_b
        else:
            blob_a = " ".join(diff.divergent_spans_a) or diff.divergent_text_a
            blob_b = " ".join(diff.divergent_spans_b) or diff.divergent_text_b
            ids_a = _find_id_matches(blob_a)
            ids_b = _find_id_matches(blob_b)
            hit_field = diff.field_path
            ex_a = diff.sample_a
            ex_b = diff.sample_b
        if not (ids_a or ids_b):
            continue
        if ids_a and ids_b and set(ids_a) == set(ids_b):
            continue
        affected.append(diff.request_id)
        reclaimable += diff.reclaimable_tokens
        if not matched_field:
            matched_field = hit_field
            sample_a = ex_a
            sample_b = ex_b
        for val in ids_a[:1] + ids_b[:1]:
            if val not in found_examples:
                found_examples.append(val)

    if not affected:
        return None, set()

    is_critical = (
        reclaimable >= block_size * 4
        or matched_field.startswith("messages[0]")
        or matched_field.startswith("tools")
    )
    severity = Severity.CRITICAL if is_critical else Severity.HIGH
    examples_str = ", ".join(found_examples[:4])
    issue = LintIssue(
        rule_id="UUID_OR_ID_IN_PREFIX",
        severity=severity,
        title="Per-request UUID or trace ID inside shared prefix",
        description=(
            f"Detected volatile identifiers ({examples_str}) inside divergent prefix spans "
            f"across {len(affected)} request(s), breaking chained block hashes from the "
            f"first mutation."
        ),
        field_path=matched_field or "messages[0].content",
        reclaimable_tokens=reclaimable,
        affected_requests=affected,
        example_a=sample_a,
        example_b=sample_b,
        fix_suggestion=(
            "Move request/session/trace IDs out of the prompt prefix into HTTP headers or "
            "structured metadata, or append them at the very end of the final user message."
        ),
        metadata={"examples": found_examples[:6]},
    )
    return issue, set(affected)


def _detect_unsorted_tool_schemas(
    requests: Sequence[RenderedRequest],
    block_size: int,
) -> tuple[LintIssue | None, set[str]]:
    groups: dict[str, list[RenderedRequest]] = defaultdict(list)
    for req in requests:
        if req.canonical_tools_json and req.raw_tools_json:
            groups[req.canonical_tools_json].append(req)

    affected: list[str] = []
    reclaimable = 0
    example_a = ""
    example_b = ""
    variant_count = 0

    for _canon, group_reqs in groups.items():
        distinct_raw: dict[str, RenderedRequest] = {}
        for req in group_reqs:
            if req.raw_tools_json is not None and req.raw_tools_json not in distinct_raw:
                distinct_raw[req.raw_tools_json] = req
        if len(distinct_raw) < 2:
            continue

        variant_count += len(distinct_raw)
        raw_values = list(distinct_raw.keys())
        if not example_a:
            example_a = raw_values[0][:140]
            example_b = raw_values[1][:140]

        # Count all requests after the first one whose raw tool JSON differed from baseline.
        baseline = group_reqs[0].raw_tools_json
        for req in group_reqs[1:]:
            if req.raw_tools_json != baseline:
                affected.append(req.request_id)
                # Tools sit at the start of the rendered prompt, so their variance invalidates
                # all full blocks across the entire request (conservative tool-span lower bound:
                # full blocks up to the end of tools, or full prompt if matched).
                tool_toks = sum(
                    max(0, sp.token_end - sp.token_start)
                    for sp in req.field_spans
                    if sp.field_path.startswith("tools[")
                )
                sys_toks = sum(
                    max(0, sp.token_end - sp.token_start)
                    for sp in req.field_spans
                    if sp.field_path == "messages[0].content"
                )
                span_toks = tool_toks + sys_toks
                if span_toks <= 0:
                    span_toks = len(req.token_ids)
                reclaimable += (span_toks // block_size) * block_size

    if not affected:
        return None, set()

    total_tokens = sum(len(r.token_ids) for r in requests)
    severity = (
        Severity.CRITICAL
        if (total_tokens > 0 and reclaimable / total_tokens >= 0.25)
        else Severity.HIGH
    )
    issue = LintIssue(
        rule_id="UNSORTED_TOOL_SCHEMAS",
        severity=severity,
        title="Non-deterministic tool schema or JSON key ordering",
        description=(
            f"Identical tool definitions were serialized in {variant_count} distinct raw orders "
            f"across {len(affected)} request(s), invalidating block 0 and all downstream KV blocks."
        ),
        field_path="tools[]",
        reclaimable_tokens=reclaimable,
        affected_requests=affected,
        example_a=example_a,
        example_b=example_b,
        fix_suggestion=(
            "Sort tools deterministically by function name before sending requests, and serialize "
            "every tool JSON schema with stable key ordering (json.dumps(..., sort_keys=True))."
        ),
        metadata={"variant_count": variant_count},
    )
    return issue, set(affected)


def _detect_multiturn_history_drift(
    requests: Sequence[RenderedRequest],
    diffs: Sequence[PairwiseDiff],
    block_size: int,
) -> tuple[LintIssue | None, set[str]]:
    affected: list[str] = []
    reclaimable = 0
    matched_field = ""
    sample_a = ""
    sample_b = ""
    seen_ids: set[str] = set()

    for diff in diffs:
        prev = requests[diff.matched_request_index]
        curr = requests[diff.request_index]
        if len(prev.messages) < 3 or len(curr.messages) < 3:
            continue

        # Compare messages[1:] up to the shared history boundary.
        # If curr extends prev (normal turn append), check messages[1 : len(prev)].
        # If same or shorter length, check messages[1 : min_len - 1] (earlier turns before final).
        shared_len = min(len(prev.messages), len(curr.messages))
        upper = shared_len if len(curr.messages) > len(prev.messages) else shared_len - 1
        if upper <= 1:
            continue

        mutated_idx: int | None = None
        mutated_key = "content"
        for m_idx in range(1, upper):
            if _msg_fingerprint(prev.messages[m_idx]) != _msg_fingerprint(curr.messages[m_idx]):
                mutated_idx = m_idx
                if prev.messages[m_idx].get("tool_calls") != curr.messages[m_idx].get(
                    "tool_calls"
                ):
                    mutated_key = "tool_calls"
                else:
                    mutated_key = "content"
                break

        if mutated_idx is None:
            continue
        if curr.request_id in seen_ids:
            continue
        seen_ids.add(curr.request_id)
        affected.append(curr.request_id)

        est_reclaim = diff.reclaimable_tokens
        if est_reclaim == 0:
            # Estimate tokens belonging to mutated message and later matching history.
            shared_after = sum(
                max(0, sp.token_end - sp.token_start)
                for sp in curr.field_spans
                if sp.field_path.startswith(f"messages[{mutated_idx}]")
            )
            est_reclaim = (shared_after // block_size) * block_size
        reclaimable += est_reclaim

        if not matched_field:
            matched_field = f"messages[{mutated_idx}].{mutated_key}"
            sample_a = str(prev.messages[mutated_idx].get(mutated_key, ""))[:140]
            sample_b = str(curr.messages[mutated_idx].get(mutated_key, ""))[:140]

    if not affected:
        return None, set()

    severity = Severity.CRITICAL if reclaimable >= block_size * 8 else Severity.HIGH
    issue = LintIssue(
        rule_id="MULTITURN_HISTORY_DRIFT",
        severity=severity,
        title="Multi-turn conversation history mutated in place",
        description=(
            f"Earlier turn(s) in messages[1+] changed across {len(affected)} multi-turn "
            f"request(s), breaking prefix reuse for the entire remaining conversation history."
        ),
        field_path=matched_field,
        reclaimable_tokens=reclaimable,
        affected_requests=affected,
        example_a=sample_a,
        example_b=sample_b,
        fix_suggestion=(
            "Keep prior conversation turns strictly immutable (append-only). Avoid rewriting, "
            "re-injecting retrieval context, or editing timestamps inside earlier "
            "user/assistant turns."
        ),
    )
    return issue, seen_ids


def _detect_dynamic_prefix_divergence(
    diffs: Sequence[PairwiseDiff],
    block_size: int,
    already_explained_requests: set[str],
) -> LintIssue | None:
    affected: list[str] = []
    reclaimable = 0
    matched_field = ""
    sample_a = ""
    sample_b = ""

    min_tail = max(16, block_size)
    for diff in diffs:
        if diff.request_id in already_explained_requests:
            continue
        if diff.reclaimable_tokens < block_size or diff.raw_matching_tail_tokens < min_tail:
            continue
        affected.append(diff.request_id)
        reclaimable += diff.reclaimable_tokens
        if not matched_field:
            matched_field = diff.field_path
            sample_a = diff.sample_a
            sample_b = diff.sample_b

    if not affected:
        return None

    severity = Severity.HIGH if reclaimable >= block_size * 8 else Severity.MEDIUM
    return LintIssue(
        rule_id="DYNAMIC_PREFIX_DIVERGENCE",
        severity=severity,
        title="Early prefix divergence with high downstream reuse",
        description=(
            f"{len(affected)} request(s) diverged early in the prompt despite sharing substantial "
            f"identical content downstream ({reclaimable} block-aligned tokens recoverable)."
        ),
        field_path=matched_field or "messages[0].content",
        reclaimable_tokens=reclaimable,
        affected_requests=affected,
        example_a=sample_a,
        example_b=sample_b,
        fix_suggestion=(
            "Reorder prompt sections so static instructions, tool schemas, and shared context "
            "precede per-request dynamic variables."
        ),
    )


def _detect_cache_salt_fragmentation(
    requests: Sequence[RenderedRequest],
    sim_summary: CacheSimSummary,
) -> LintIssue | None:
    salted = [r for r in requests if r.cache_salt is not None and r.cache_salt != ""]
    if len(salted) < 2:
        return None

    unique_salts = {r.cache_salt for r in salted}
    uniqueness_ratio = len(unique_salts) / len(salted)
    if uniqueness_ratio < 0.8:
        return None

    unsalted_sim = simulate_cache(
        requests,
        block_size=sim_summary.block_size,
        hash_algo=sim_summary.hash_algo,
        max_kv_blocks=None,
        ignore_salt=True,
    )
    reclaimable = max(0, unsalted_sim.oracle_hit_tokens - sim_summary.oracle_hit_tokens)
    total_tokens = sim_summary.total_tokens
    severity = (
        Severity.CRITICAL
        if (total_tokens > 0 and reclaimable / total_tokens >= 0.25)
        else Severity.HIGH
    )

    sample_salts = sorted(str(s) for s in unique_salts)
    return LintIssue(
        rule_id="CACHE_SALT_FRAGMENTATION",
        severity=severity,
        title="cache_salt fragmentation prevents cross-request prefix reuse",
        description=(
            f"{len(unique_salts)} of {len(salted)} salted requests ({uniqueness_ratio:.0%}) "
            f"use unique cache_salt values, isolating block 0 hashes and losing ~{reclaimable} "
            f"reclaimable tokens."
        ),
        field_path="cache_salt",
        reclaimable_tokens=reclaimable,
        affected_requests=[r.request_id for r in salted],
        example_a=sample_salts[0] if sample_salts else "",
        example_b=sample_salts[1] if len(sample_salts) > 1 else "",
        fix_suggestion=(
            "Scope cache_salt to coarse tenant/workspace boundaries instead of unique "
            "request/user IDs, or omit cache_salt for shared public system prefixes."
        ),
        metadata={
            "salted_requests": len(salted),
            "unique_salts": len(unique_salts),
            "uniqueness_ratio": uniqueness_ratio,
        },
    )


def _detect_block_alignment_issues(
    sim_summary: CacheSimSummary,
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    block_size = sim_summary.block_size
    if not sim_summary.requests:
        return issues

    short_reqs = [r for r in sim_summary.requests if 0 < r.total_tokens < block_size]
    if short_reqs:
        ratio = len(short_reqs) / len(sim_summary.requests)
        severity = Severity.HIGH if (block_size >= 64 or ratio >= 0.3) else Severity.MEDIUM
        hybrid_note = (
            " This is especially severe for hybrid Mamba/attention models using block sizes >=64."
            if block_size >= 64
            else ""
        )
        issues.append(
            LintIssue(
                rule_id="PROMPT_SHORTER_THAN_BLOCK_SIZE",
                severity=severity,
                title=f"Prompts shorter than block_size ({block_size})",
                description=(
                    f"{len(short_reqs)} of {len(sim_summary.requests)} request(s) are shorter "
                    f"than {block_size} tokens and cannot produce a single hashable full KV block "
                    f"(0% cacheability).{hybrid_note}"
                ),
                field_path="prompt",
                reclaimable_tokens=0,
                affected_requests=[r.request_id for r in short_reqs],
                example_a=f"min_tokens={min(r.total_tokens for r in short_reqs)}",
                example_b=f"block_size={block_size}",
                fix_suggestion=(
                    "Consolidate or expand reusable system instructions if APC is expected to hit, "
                    "or configure a smaller block_size when supported by the model architecture."
                ),
                metadata={"short_request_count": len(short_reqs), "block_size": block_size},
            )
        )

    # Check tail partial-block waste across prompts that have at least one full block.
    multi_block_reqs = [r for r in sim_summary.requests if r.total_tokens >= block_size]
    if multi_block_reqs:
        mb_total = sum(r.total_tokens for r in multi_block_reqs)
        mb_partial = sum(r.partial_tail_tokens for r in multi_block_reqs)
        overall_waste = (mb_partial / mb_total) if mb_total > 0 else 0.0
        wasteful_reqs = [r for r in multi_block_reqs if r.partial_waste_ratio > 0.35]

        if overall_waste > 0.35 or (len(wasteful_reqs) / len(multi_block_reqs)) >= 0.5:
            issues.append(
                LintIssue(
                    rule_id="LARGE_BLOCK_ALIGNMENT_WASTE",
                    severity=Severity.MEDIUM,
                    title="High trailing partial-block alignment waste",
                    description=(
                        f"{overall_waste:.1%} of tokens across multi-block requests "
                        f"({mb_partial}/{mb_total}) sit in unhashed partial tail blocks "
                        f"(>35% threshold)."
                    ),
                    field_path="prompt",
                    reclaimable_tokens=0,
                    affected_requests=[
                        r.request_id for r in (wasteful_reqs or multi_block_reqs)
                    ],
                    example_a=f"partial_tokens={mb_partial}",
                    example_b=f"waste_ratio={overall_waste:.1%}",
                    fix_suggestion=(
                        "Reduce block_size (e.g., 16 instead of 64/128) or align shared static "
                        "prefixes close to an exact multiple of block_size before appending "
                        "dynamic input."
                    ),
                    metadata={"overall_waste_ratio": overall_waste, "block_size": block_size},
                )
            )

    return issues


def _detect_engine_issues(
    sim_summary: CacheSimSummary,
    metrics_delta: MetricsDelta | None,
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    theoretical = sim_summary.theoretical_hit_rate
    total_tokens = sim_summary.total_tokens
    block_size = sim_summary.block_size

    # Bounded LRU eviction thrashing.
    if sim_summary.lru_hit_rate is not None:
        lru_gap = theoretical - sim_summary.lru_hit_rate
        if lru_gap >= 0.10 or (sim_summary.eviction_lost_blocks > 0 and lru_gap >= 0.05):
            if lru_gap >= 0.25:
                severity = Severity.CRITICAL
            elif lru_gap >= 0.15:
                severity = Severity.HIGH
            else:
                severity = Severity.MEDIUM
            issues.append(
                LintIssue(
                    rule_id="KV_CACHE_EVICTION_THRASHING",
                    severity=severity,
                    title="KV-cache LRU eviction thrashing",
                    description=(
                        f"Simulated LRU hit rate ({sim_summary.lru_hit_rate:.1%}) trails the "
                        f"infinite Oracle cache ({theoretical:.1%}) by {lru_gap:.1%} "
                        f"({sim_summary.eviction_lost_blocks} evicted blocks / "
                        f"{sim_summary.eviction_lost_tokens} tokens lost)."
                    ),
                    field_path="engine.kv_cache_pool",
                    reclaimable_tokens=sim_summary.eviction_lost_tokens,
                    affected_requests=[
                        r.request_id for r in sim_summary.requests if r.evicted_blocks > 0
                    ],
                    example_a=f"theoretical={theoretical:.1%}",
                    example_b=(
                        f"lru={sim_summary.lru_hit_rate:.1%} "
                        f"(max_kv_blocks={sim_summary.max_kv_blocks})"
                    ),
                    fix_suggestion=(
                        "Increase vLLM KV-cache headroom (raise --gpu-memory-utilization, reduce "
                        "max_model_len/concurrency, or add replicas with prefix-aware routing)."
                    ),
                    metadata={
                        "lru_gap": lru_gap,
                        "evicted_blocks": sim_summary.eviction_lost_blocks,
                        "max_kv_blocks": sim_summary.max_kv_blocks,
                    },
                )
            )

    if metrics_delta is None:
        return issues

    # APC disabled at the engine layer.
    if metrics_delta.enable_prefix_caching is False:
        issues.append(
            LintIssue(
                rule_id="ENGINE_APC_DISABLED",
                severity=Severity.CRITICAL,
                title="Automatic Prefix Caching is disabled in vLLM",
                description=(
                    "vLLM /metrics reports enable_prefix_caching=False in vllm:cache_config_info, "
                    "preventing all KV-cache block reuse regardless of prompt hygiene."
                ),
                field_path="engine.enable_prefix_caching",
                reclaimable_tokens=sim_summary.oracle_hit_tokens,
                affected_requests=[r.request_id for r in sim_summary.requests],
                example_a="enable_prefix_caching=False",
                example_b=f"theoretical_hit_rate={theoretical:.1%}",
                fix_suggestion=(
                    "Restart vLLM with --enable-prefix-caching (default on in vLLM V1)."
                ),
            )
        )

    # Actual /metrics vs. theoretical hit rate gap (>= 15 percentage points).
    if metrics_delta.actual_hit_rate is not None:
        gap = theoretical - metrics_delta.actual_hit_rate
        if gap >= 0.15:
            peak_kv = metrics_delta.peak_kv_cache_usage_perc
            preemptions = metrics_delta.preemptions_delta
            kv_pressure = (peak_kv is not None and peak_kv >= 0.90) or (
                preemptions is not None and preemptions > 0
            )
            severity = Severity.CRITICAL if gap >= 0.30 else Severity.HIGH
            lost_tokens = (int(round(gap * total_tokens)) // block_size) * block_size

            if kv_pressure:
                cause = (
                    f"High KV-cache pressure detected (peak usage={peak_kv:.1%}"
                    if peak_kv is not None
                    else "Preemptions detected"
                )
                if preemptions is not None and preemptions > 0:
                    cause += f", preemptions_delta={preemptions:.0f}"
                if peak_kv is not None:
                    cause += ")"
                fix = (
                    "Reduce KV-cache eviction pressure: increase --gpu-memory-utilization, "
                    "cap --max-num-seqs, or scale out replicas with prefix-aware routing."
                )
            else:
                cause = (
                    "KV-cache usage stayed below pressure threshold, suggesting non-sticky "
                    "load-balancer routing across replicas, tokenizer mismatch, or differing "
                    "block_size."
                )
                fix = (
                    "Enable prefix-aware/sticky routing on your gateway (consistent hashing on "
                    "system prompt/session), verify --block-size matches vLLM's cache_config_info, "
                    "and ensure the analyzer uses the exact same tokenizer as vLLM."
                )

            issues.append(
                LintIssue(
                    rule_id="ENGINE_VS_THEORETICAL_GAP",
                    severity=severity,
                    title="Actual vLLM hit rate far below theoretical cacheability",
                    description=(
                        f"vLLM /metrics hit rate ({metrics_delta.actual_hit_rate:.1%}) trails "
                        f"theoretical hit rate ({theoretical:.1%}) by {gap:.1%} "
                        f"(>=15 pts threshold). {cause}"
                    ),
                    field_path="engine.vllm_metrics",
                    reclaimable_tokens=lost_tokens,
                    affected_requests=[r.request_id for r in sim_summary.requests],
                    example_a=f"theoretical={theoretical:.1%}",
                    example_b=f"actual_metrics={metrics_delta.actual_hit_rate:.1%}",
                    fix_suggestion=fix,
                    metadata={
                        "gap": gap,
                        "kv_pressure": kv_pressure,
                        "peak_kv_cache_usage_perc": peak_kv,
                        "preemptions_delta": preemptions,
                        "source_version": metrics_delta.source_version,
                    },
                )
            )

    return issues


def _compute_blame_verdict(
    issues: Sequence[LintIssue],
    sim_summary: CacheSimSummary,
    metrics_delta: MetricsDelta | None,
) -> BlameVerdict:
    lru_gap = (
        sim_summary.theoretical_hit_rate - sim_summary.lru_hit_rate
        if sim_summary.lru_hit_rate is not None
        else None
    )
    actual_gap = (
        sim_summary.theoretical_hit_rate - metrics_delta.actual_hit_rate
        if (metrics_delta is not None and metrics_delta.actual_hit_rate is not None)
        else None
    )

    rule_ids = {i.rule_id for i in issues if i.severity != Severity.INFO}
    has_app = bool(rule_ids & _APP_RULE_IDS)
    has_engine = bool(rule_ids & _ENGINE_RULE_IDS)

    if "ENGINE_APC_DISABLED" in rule_ids:
        return BlameVerdict(
            category="engine_config",
            label="ENGINE CONFIG (APC Disabled)",
            summary="vLLM has Automatic Prefix Caching disabled. Enable it before tuning prompts.",
            theoretical_vs_lru_gap=lru_gap,
            theoretical_vs_actual_gap=actual_gap,
        )

    if has_app and has_engine:
        return BlameVerdict(
            category="mixed",
            label="MIXED (App Prompts + Engine/Infra)",
            summary=(
                "Both prompt-level cache busters and engine/eviction/routing gaps are suppressing "
                "your hit rate. Fix deterministic prefixes first, then address KV capacity/routing."
            ),
            theoretical_vs_lru_gap=lru_gap,
            theoretical_vs_actual_gap=actual_gap,
        )

    if has_engine:
        gap_issue = next((i for i in issues if i.rule_id == "ENGINE_VS_THEORETICAL_GAP"), None)
        eviction_driven = "KV_CACHE_EVICTION_THRASHING" in rule_ids or bool(
            gap_issue and gap_issue.metadata.get("kv_pressure")
        )
        if eviction_driven:
            return BlameVerdict(
                category="engine_eviction",
                label="ENGINE / EVICTION",
                summary=(
                    "Prompts are cache-friendly, but KV-cache capacity eviction or preemption is "
                    "discarding reusable prefix blocks."
                ),
                theoretical_vs_lru_gap=lru_gap,
                theoretical_vs_actual_gap=actual_gap,
            )
        return BlameVerdict(
            category="engine_routing_or_other",
            label="ENGINE / ROUTING",
            summary=(
                "Prompts are cache-friendly with no KV memory pressure, pointing to non-sticky "
                "routing across replicas, block_size mismatch, or tokenizer mismatch."
            ),
            theoretical_vs_lru_gap=lru_gap,
            theoretical_vs_actual_gap=actual_gap,
        )

    if has_app:
        return BlameVerdict(
            category="app_prompt",
            label="APP / PROMPT BUG",
            summary=(
                "Low prefix cache hit rate is caused by volatile or misaligned prompt construction "
                "on the client/application side."
            ),
            theoretical_vs_lru_gap=lru_gap,
            theoretical_vs_actual_gap=actual_gap,
        )

    return BlameVerdict(
        category="healthy",
        label="HEALTHY",
        summary="No prefix cache-busting issues or engine-side gaps detected.",
        theoretical_vs_lru_gap=lru_gap,
        theoretical_vs_actual_gap=actual_gap,
    )


def evaluate_rules(
    requests: Sequence[RenderedRequest],
    sim_summary: CacheSimSummary,
    diffs: Sequence[PairwiseDiff],
    metrics_delta: MetricsDelta | None = None,
) -> tuple[list[LintIssue], BlameVerdict]:
    """Run all 8 diagnostic detectors, sort issues, and attribute blame."""
    block_size = sim_summary.block_size
    issues: list[LintIssue] = []
    explained_requests: set[str] = set()

    ts_issue, ts_reqs = _detect_timestamp_in_prefix(diffs, block_size)
    if ts_issue is not None:
        issues.append(ts_issue)
        explained_requests.update(ts_reqs)

    id_issue, id_reqs = _detect_uuid_or_id_in_prefix(diffs, block_size)
    if id_issue is not None:
        issues.append(id_issue)
        explained_requests.update(id_reqs)

    tool_issue, tool_reqs = _detect_unsorted_tool_schemas(requests, block_size)
    if tool_issue is not None:
        issues.append(tool_issue)
        explained_requests.update(tool_reqs)

    drift_issue, drift_reqs = _detect_multiturn_history_drift(requests, diffs, block_size)
    if drift_issue is not None:
        issues.append(drift_issue)
        explained_requests.update(drift_reqs)

    dyn_issue = _detect_dynamic_prefix_divergence(diffs, block_size, explained_requests)
    if dyn_issue is not None:
        issues.append(dyn_issue)

    salt_issue = _detect_cache_salt_fragmentation(requests, sim_summary)
    if salt_issue is not None:
        issues.append(salt_issue)

    issues.extend(_detect_block_alignment_issues(sim_summary))
    issues.extend(_detect_engine_issues(sim_summary, metrics_delta))

    issues.sort(key=lambda item: (SEVERITY_RANK[item.severity], -item.reclaimable_tokens))
    verdict = _compute_blame_verdict(issues, sim_summary, metrics_delta)
    return issues, verdict
