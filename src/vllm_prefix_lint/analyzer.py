"""End-to-end orchestration, trace loading, speedup estimation, and demo payloads."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vllm_prefix_lint.block_sim import simulate_cache
from vllm_prefix_lint.diff_engine import compute_diffs
from vllm_prefix_lint.models import AnalysisReport, MetricsDelta, RenderedRequest
from vllm_prefix_lint.rules import evaluate_rules
from vllm_prefix_lint.tokenizer import TokenizerBackend, load_tokenizer, render_request

# Fraction of warm TTFT modeled as non-prefill overhead (tokenization, scheduling, first decode).
_FIXED_TTFT_OVERHEAD = 0.15


def load_trace_file(path: str | Path) -> list[dict[str, Any]]:
    """Load OpenAI-compatible request payloads from a JSONL file or JSON array."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Trace file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {file_path}")
        payloads: list[dict[str, Any]] = []
        for idx, item in enumerate(data, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Entry #{idx} in {file_path} must be a JSON object")
            payloads.append(item)
        return payloads

    payloads = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {file_path}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no} of {file_path} must be a JSON object")
        payloads.append(item)
    return payloads


def estimate_warm_ttft_speedup(
    current_hit_rate: float,
    potential_hit_rate: float,
    fixed_overhead: float = _FIXED_TTFT_OVERHEAD,
) -> float:
    """Estimate warm-TTFT speedup ratio from increasing prefix-cache hit rate.

    Models TTFT as ``fixed_overhead + (1 - fixed_overhead) * (1 - hit_rate)``.
    """
    h_curr = max(0.0, min(1.0, current_hit_rate))
    h_opt = max(h_curr, min(1.0, potential_hit_rate))
    cost_curr = fixed_overhead + (1.0 - fixed_overhead) * (1.0 - h_curr)
    cost_opt = fixed_overhead + (1.0 - fixed_overhead) * (1.0 - h_opt)
    if cost_opt <= 0.0:
        return 1.0
    return cost_curr / cost_opt


def _compute_reclaimable_and_potential(
    requests: Sequence[RenderedRequest],
    sim_summary_oracle_hits: int,
    sim_summary_full_blocks: int,
    sim_summary_total_tokens: int,
    sim_summary_eviction_lost: int,
    block_size: int,
    diffs_reclaimable: int,
    issues_by_rule: dict[str, int],
) -> tuple[int, float]:
    """Compute deduplicated reclaimable tokens and achievable potential hit rate."""
    if sim_summary_total_tokens <= 0:
        return 0, 0.0

    # Strict upper bound: total tokens in full blocks minus cold-start first request's full blocks
    # minus blocks already hitting in Oracle cache.
    total_full_tokens = sim_summary_full_blocks * block_size
    first_req_full_tokens = (
        (len(requests[0].token_ids) // block_size) * block_size if requests else 0
    )
    max_additional_oracle = max(
        0, total_full_tokens - first_req_full_tokens - sim_summary_oracle_hits
    )

    app_candidates = [
        diffs_reclaimable,
        issues_by_rule.get("UNSORTED_TOOL_SCHEMAS", 0),
        issues_by_rule.get("CACHE_SALT_FRAGMENTATION", 0),
    ]
    app_reclaimable = min(max_additional_oracle, max(app_candidates, default=0))
    total_reclaimable = min(
        max(0, total_full_tokens - sim_summary_oracle_hits),
        app_reclaimable,
    )
    potential_hit_tokens = min(total_full_tokens, sim_summary_oracle_hits + total_reclaimable)
    potential_hit_rate = potential_hit_tokens / sim_summary_total_tokens

    # If eviction is the bottleneck (no app bugs), surface eviction-lost tokens cleanly.
    reported_reclaimable = (
        total_reclaimable
        if total_reclaimable > 0
        else min(total_full_tokens, sim_summary_eviction_lost)
    )
    return reported_reclaimable, potential_hit_rate


def analyze_payloads(
    payloads: Sequence[dict[str, Any]],
    *,
    model: str = "approx",
    block_size: int = 16,
    max_kv_blocks: int | None = None,
    hash_algo: str = "sha256",
    trust_remote_code: bool = False,
    lookback_window: int = 40,
    metrics_delta: MetricsDelta | None = None,
    tokenizer: TokenizerBackend | None = None,
) -> AnalysisReport:
    """Run the full simulation, diff, rule evaluation, and reporting pipeline."""
    tok = (
        tokenizer
        if tokenizer is not None
        else load_tokenizer(model, trust_remote_code=trust_remote_code)
    )

    rendered: list[RenderedRequest] = []
    for idx, payload in enumerate(payloads):
        req_id = str(payload.get("request_id") or payload.get("id") or f"req-{idx + 1:04d}")
        rendered.append(render_request(payload, tok, request_id=req_id))

    sim_summary = simulate_cache(
        rendered,
        block_size=block_size,
        hash_algo=hash_algo,
        max_kv_blocks=max_kv_blocks,
    )
    diffs = compute_diffs(
        rendered,
        tokenizer=tok,
        block_size=block_size,
        lookback_window=lookback_window,
    )
    issues, blame_verdict = evaluate_rules(
        rendered,
        sim_summary=sim_summary,
        diffs=diffs,
        metrics_delta=metrics_delta,
    )

    issues_by_rule = {issue.rule_id: issue.reclaimable_tokens for issue in issues}
    diffs_reclaimable = sum(d.reclaimable_tokens for d in diffs)

    reclaimable_tokens, potential_hit_rate = _compute_reclaimable_and_potential(
        requests=rendered,
        sim_summary_oracle_hits=sim_summary.oracle_hit_tokens,
        sim_summary_full_blocks=sim_summary.total_full_blocks,
        sim_summary_total_tokens=sim_summary.total_tokens,
        sim_summary_eviction_lost=sim_summary.eviction_lost_tokens,
        block_size=block_size,
        diffs_reclaimable=diffs_reclaimable,
        issues_by_rule=issues_by_rule,
    )

    actual_hit_rate = metrics_delta.actual_hit_rate if metrics_delta is not None else None
    effective_baseline = (
        actual_hit_rate
        if actual_hit_rate is not None
        else (
            sim_summary.lru_hit_rate
            if sim_summary.lru_hit_rate is not None
            else sim_summary.theoretical_hit_rate
        )
    )
    prefill_saved_pct = (
        (reclaimable_tokens / sim_summary.total_tokens) if sim_summary.total_tokens > 0 else 0.0
    )
    speedup = estimate_warm_ttft_speedup(effective_baseline, potential_hit_rate)
    vs_cold_speedup = estimate_warm_ttft_speedup(0.0, potential_hit_rate)

    metadata: dict[str, Any] = {
        "tokenizer": tok.name,
        "hash_fallback_used": sim_summary.hash_fallback_used,
        "requested_hash_algo": sim_summary.requested_hash_algo,
        "vs_cold_ttft_speedup": vs_cold_speedup,
        "diffs_reclaimable_tokens": diffs_reclaimable,
    }

    return AnalysisReport(
        model=tok.name,
        block_size=block_size,
        hash_algo=sim_summary.hash_algo,
        max_kv_blocks=max_kv_blocks,
        request_count=len(rendered),
        total_tokens=sim_summary.total_tokens,
        theoretical_hit_rate=sim_summary.theoretical_hit_rate,
        lru_hit_rate=sim_summary.lru_hit_rate,
        actual_hit_rate=actual_hit_rate,
        potential_hit_rate=potential_hit_rate,
        reclaimable_tokens=reclaimable_tokens,
        estimated_prefill_saved_pct=prefill_saved_pct,
        estimated_warm_ttft_speedup=speedup,
        blame_verdict=blame_verdict,
        sim_summary=sim_summary,
        diffs=diffs,
        issues=issues,
        metrics_delta=metrics_delta,
        metadata=metadata,
    )


def analyze_trace_file(
    path: str | Path,
    *,
    model: str = "approx",
    block_size: int = 16,
    max_kv_blocks: int | None = None,
    hash_algo: str = "sha256",
    trust_remote_code: bool = False,
    lookback_window: int = 40,
    metrics_delta: MetricsDelta | None = None,
) -> AnalysisReport:
    """Load a trace file and run the complete analysis pipeline."""
    payloads = load_trace_file(path)
    return analyze_payloads(
        payloads,
        model=model,
        block_size=block_size,
        max_kv_blocks=max_kv_blocks,
        hash_algo=hash_algo,
        trust_remote_code=trust_remote_code,
        lookback_window=lookback_window,
        metrics_delta=metrics_delta,
    )


def build_demo_payloads() -> list[dict[str, Any]]:
    """Build a self-contained 12-request cache-buster demo trace."""
    tool_search = {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal engineering runbooks, RFCs, and architecture docs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Semantic search query."},
                    "top_k": {"type": "integer", "description": "Maximum documents to return."},
                },
                "required": ["query"],
            },
        },
    }
    tool_sql = {
        "type": "function",
        "function": {
            "name": "query_warehouse",
            "description": "Execute a read-only SQL query against the analytics warehouse.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "Parameterized SELECT statement."},
                    "limit": {"type": "integer", "description": "Row cap (max 500)."},
                },
                "required": ["sql"],
            },
        },
    }
    static_policy = (
        "You are an expert SRE and distributed-systems assistant for a large-scale inference "
        "platform serving OpenAI-compatible workloads on vLLM V1. Always follow these rules:\n"
        "1. Verify SLO burn rate, KV-cache utilization, preemption counters, and routing "
        "stickiness before suggesting GPU scaling changes.\n"
        "2. Never fabricate metrics, latencies, commit hashes, or cluster hostnames; state "
        "clearly when telemetry is missing or inconclusive.\n"
        "3. Prefer minimal, reversible mitigations with explicit rollback criteria and "
        "blast-radius estimates for production incidents.\n"
        "4. Cite the exact runbook section, Prometheus metric name, and flag name when "
        "recommending configuration adjustments.\n"
        "5. Keep explanations crisp, structured, and grounded in first-principles queueing "
        "and GPU memory-bandwidth math so on-call engineers can act quickly under pressure.\n"
        "6. Double-check block alignment, tokenizer parity, and cache_salt scoping before "
        "concluding that Automatic Prefix Caching is regressing at the engine layer."
    )
    questions = [
        "Why did p99 TTFT spike on cluster west-2 after the 14:00 deploy?",
        "How do I check whether KV-cache eviction is driving preemptions?",
        "What Prometheus metric confirms enable_prefix_caching is true?",
        "Why do alternating tool definitions tank prefix cache hit rate?",
        "Should we raise gpu_memory_utilization or add replicas first?",
        "How does cache_salt interact with multi-tenant SaaS traffic?",
        "Why are hybrid Mamba blocks harder to cache for short prompts?",
        "What is the quickest rollback if sticky routing breaks health checks?",
        "How should we bucket timestamps in an agent system prompt?",
        "Why does mutating an earlier user turn break the whole conversation?",
        "How do we verify vLLM tokenizer matches our offline lint trace?",
        "Summarize the top three checks for a cold-cache incident.",
    ]

    payloads: list[dict[str, Any]] = []
    for i, question in enumerate(questions):
        ts = f"2026-12-31T10:{10 + i:02d}:{5 + (i * 4) % 50:02d}Z"
        req_uuid = f"11111111-2222-4333-8444-{i + 1:012x}"
        tools = [tool_search, tool_sql] if i % 2 == 0 else [tool_sql, tool_search]
        payloads.append(
            {
                "request_id": f"demo-{i + 1:02d}",
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "tools": tools,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"[time={ts}] [request_id={req_uuid}] "
                            f"{static_policy}"
                        ),
                    },
                    {"role": "user", "content": question},
                ],
            }
        )
    return payloads
