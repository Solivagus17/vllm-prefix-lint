"""Core dataclasses and enums for vllm-prefix-lint."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Issue severity levels ordered from most to least urgent."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    INFO = "INFO"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.INFO: 3,
}


class BlockStatus(str, Enum):
    """Visual classification for a KV-cache block slot."""

    HIT = "hit"
    MISS = "miss"
    EVICTED = "evicted"
    PARTIAL = "partial"


@dataclass(slots=True)
class FieldSpan:
    """Maps a JSON field path in an OpenAI request payload to char and token spans."""

    field_path: str
    char_start: int
    char_end: int
    token_start: int
    token_end: int
    text: str = ""


@dataclass(slots=True)
class RenderedRequest:
    """A normalized, tokenized request with field provenance metadata."""

    request_id: str
    rendered_text: str
    token_ids: list[int]
    field_spans: list[FieldSpan] = field(default_factory=list)
    cache_salt: str | None = None
    raw_payload: dict[str, Any] = field(default_factory=dict)
    raw_tools_json: str | None = None
    canonical_tools_json: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    timestamp: float | None = None


@dataclass(slots=True)
class BlockRecord:
    """Simulation record for a single fixed-size or trailing partial KV-cache block."""

    index: int
    token_ids: tuple[int, ...]
    is_full: bool
    block_hash: str | None
    hit: bool
    oracle_hit: bool
    lru_hit: bool
    evicted: bool = False

    @property
    def status(self) -> BlockStatus:
        if not self.is_full:
            return BlockStatus.PARTIAL
        if self.evicted:
            return BlockStatus.EVICTED
        if self.oracle_hit:
            return BlockStatus.HIT
        return BlockStatus.MISS


@dataclass(slots=True)
class RequestSimResult:
    """Per-request KV-cache simulation results."""

    request_id: str
    request_index: int
    total_tokens: int
    full_blocks: int
    partial_tail_tokens: int
    oracle_hit_blocks: int
    lru_hit_blocks: int
    evicted_blocks: int
    cache_salt: str | None
    blocks: list[BlockRecord] = field(default_factory=list)

    @property
    def oracle_hit_tokens(self) -> int:
        if not self.blocks:
            return 0
        return sum(len(b.token_ids) for b in self.blocks if b.oracle_hit)

    @property
    def lru_hit_tokens(self) -> int:
        if not self.blocks:
            return 0
        return sum(len(b.token_ids) for b in self.blocks if b.lru_hit)

    @property
    def oracle_hit_rate(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return self.oracle_hit_tokens / self.total_tokens

    @property
    def lru_hit_rate(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return self.lru_hit_tokens / self.total_tokens

    @property
    def partial_waste_ratio(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return self.partial_tail_tokens / self.total_tokens

    @property
    def eviction_lost_blocks(self) -> int:
        return self.evicted_blocks


@dataclass(slots=True)
class CacheSimSummary:
    """Aggregate Oracle vs. LRU KV-cache simulation results."""

    block_size: int
    hash_algo: str
    max_kv_blocks: int | None
    total_requests: int
    total_tokens: int
    total_full_blocks: int
    total_partial_tokens: int
    oracle_hit_blocks: int
    oracle_hit_tokens: int
    lru_hit_blocks: int
    lru_hit_tokens: int
    eviction_lost_blocks: int
    eviction_lost_tokens: int
    theoretical_hit_rate: float
    lru_hit_rate: float | None
    unique_oracle_blocks: int
    requests: list[RequestSimResult] = field(default_factory=list)
    requested_hash_algo: str | None = None
    hash_fallback_used: bool = False


@dataclass(slots=True)
class RecoverySpan:
    """A contiguous matching span after the first divergence point."""

    offset_a: int
    offset_b: int
    length: int


@dataclass(slots=True)
class PairwiseDiff:
    """Two-pass LCP and post-divergence recovery result for a request pair."""

    request_index: int
    request_id: str
    matched_request_index: int
    matched_request_id: str
    similarity_score: float
    divergence_token: int
    divergence_block: int
    common_prefix_tokens: int
    reclaimable_tokens: int
    reclaimable_blocks: int
    raw_matching_tail_tokens: int
    field_path: str
    sample_a: str
    sample_b: str
    divergent_text_a: str = ""
    divergent_text_b: str = ""
    divergent_spans_a: list[str] = field(default_factory=list)
    divergent_spans_b: list[str] = field(default_factory=list)
    divergent_context_a: list[tuple[str, int, int]] = field(default_factory=list)
    divergent_context_b: list[tuple[str, int, int]] = field(default_factory=list)
    divergent_fields: list[str] = field(default_factory=list)
    recovery_spans: list[RecoverySpan] = field(default_factory=list)


@dataclass(slots=True)
class LintIssue:
    """A single diagnosed cache-busting issue."""

    rule_id: str
    severity: Severity
    title: str
    description: str
    field_path: str
    reclaimable_tokens: int
    affected_requests: list[str] = field(default_factory=list)
    example_a: str = ""
    example_b: str = ""
    fix_suggestion: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MetricsSnapshot:
    """Parsed snapshot from a vLLM Prometheus /metrics endpoint."""

    timestamp: float
    prefix_cache_hits: float | None = None
    prefix_cache_queries: float | None = None
    gpu_prefix_cache_hit_rate: float | None = None
    kv_cache_usage_perc: float | None = None
    num_preemptions: float | None = None
    block_size: int | None = None
    enable_prefix_caching: bool | None = None
    source_version: str = "unknown"
    raw_labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class MetricsDelta:
    """Counter delta and peak pressure stats across a measurement window."""

    start_timestamp: float
    end_timestamp: float
    duration_seconds: float
    hits_delta: float | None = None
    queries_delta: float | None = None
    actual_hit_rate: float | None = None
    preemptions_delta: float | None = None
    peak_kv_cache_usage_perc: float | None = None
    block_size: int | None = None
    enable_prefix_caching: bool | None = None
    source_version: str = "unknown"


@dataclass(slots=True)
class BlameVerdict:
    """Attribution distinguishing app/prompt issues from engine/infra issues."""

    category: str
    label: str
    summary: str
    theoretical_vs_lru_gap: float | None = None
    theoretical_vs_actual_gap: float | None = None


@dataclass(slots=True)
class AnalysisReport:
    """Complete diagnostic report returned by the analyzer."""

    model: str
    block_size: int
    hash_algo: str
    max_kv_blocks: int | None
    request_count: int
    total_tokens: int
    theoretical_hit_rate: float
    lru_hit_rate: float | None
    actual_hit_rate: float | None
    potential_hit_rate: float
    reclaimable_tokens: int
    estimated_prefill_saved_pct: float
    estimated_warm_ttft_speedup: float
    blame_verdict: BlameVerdict
    sim_summary: CacheSimSummary
    diffs: list[PairwiseDiff] = field(default_factory=list)
    issues: list[LintIssue] = field(default_factory=list)
    metrics_delta: MetricsDelta | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        data = asdict(self)
        data["issues"] = [
            {**asdict(issue), "severity": issue.severity.value} for issue in self.issues
        ]
        # Avoid bloating JSON with raw per-block token_id arrays while preserving status & hash.
        for req_data, req_obj in zip(
            data["sim_summary"]["requests"], self.sim_summary.requests, strict=True
        ):
            req_data["oracle_hit_rate"] = req_obj.oracle_hit_rate
            req_data["lru_hit_rate"] = req_obj.lru_hit_rate
            req_data["partial_waste_ratio"] = req_obj.partial_waste_ratio
            req_data["blocks"] = [
                {
                    "index": b.index,
                    "length": len(b.token_ids),
                    "is_full": b.is_full,
                    "block_hash": b.block_hash,
                    "hit": b.hit,
                    "oracle_hit": b.oracle_hit,
                    "lru_hit": b.lru_hit,
                    "evicted": b.evicted,
                    "status": b.status.value,
                }
                for b in req_obj.blocks
            ]
        return data
