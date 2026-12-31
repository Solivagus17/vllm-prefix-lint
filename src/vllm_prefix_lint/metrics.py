"""Prometheus /metrics parser and sync/async scrapers for vLLM V1 & V0."""

from __future__ import annotations

import math
import re
import time
from typing import Any

from vllm_prefix_lint.models import MetricsDelta, MetricsSnapshot

_SAMPLE_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])"
    r"(?:\s+\S+)?$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _unescape_label_value(raw: str) -> str:
    return raw.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")


def _parse_labels(raw_labels: str | None) -> dict[str, str]:
    if not raw_labels:
        return {}
    return {m.group(1): _unescape_label_value(m.group(2)) for m in _LABEL_RE.finditer(raw_labels)}


def _parse_bool_label(val: str | None) -> bool | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    return None


def _sum_metric(series: dict[str, list[tuple[dict[str, str], float]]], name: str) -> float | None:
    samples = series.get(name)
    if not samples:
        return None
    valid = [v for _, v in samples if math.isfinite(v)]
    if not valid:
        return None
    return sum(valid)


def _max_metric(series: dict[str, list[tuple[dict[str, str], float]]], name: str) -> float | None:
    samples = series.get(name)
    if not samples:
        return None
    valid = [v for _, v in samples if math.isfinite(v)]
    if not valid:
        return None
    return max(valid)


def parse_prometheus_metrics(text: str, timestamp: float | None = None) -> MetricsSnapshot:
    """Parse Prometheus exposition text from vLLM V1 or V0 ``/metrics``."""
    ts = time.time() if timestamp is None else float(timestamp)
    series: dict[str, list[tuple[dict[str, str], float]]] = {}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _SAMPLE_LINE_RE.match(stripped)
        if not match:
            continue
        metric_name = match.group(1)
        labels = _parse_labels(match.group(2))
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        series.setdefault(metric_name, []).append((labels, value))

    # Hits & queries: prefer V1 stable `_total`, fall back to unsuffixed V1.
    hits_total = _sum_metric(series, "vllm:prefix_cache_hits_total")
    queries_total = _sum_metric(series, "vllm:prefix_cache_queries_total")
    hits_unsuff = _sum_metric(series, "vllm:prefix_cache_hits")
    queries_unsuff = _sum_metric(series, "vllm:prefix_cache_queries")

    source_version = "unknown"
    if hits_total is not None or queries_total is not None:
        prefix_hits = hits_total
        prefix_queries = queries_total
        source_version = "v1_total"
    elif hits_unsuff is not None or queries_unsuff is not None:
        prefix_hits = hits_unsuff
        prefix_queries = queries_unsuff
        source_version = "v1_unsuffixed"
    else:
        prefix_hits = None
        prefix_queries = None

    # V0 gauge fallback.
    gpu_hit_rate = _max_metric(series, "vllm:gpu_prefix_cache_hit_rate")
    if source_version == "unknown" and gpu_hit_rate is not None:
        source_version = "v0_gauge"

    # KV-cache usage gauge (V1 preferred, V0 fallback).
    kv_usage = _max_metric(series, "vllm:kv_cache_usage_perc")
    if kv_usage is None:
        kv_usage = _max_metric(series, "vllm:gpu_cache_usage_perc")

    # Preemptions counter (V1 stable `_total` preferred, unsuffixed fallback).
    preemptions = _sum_metric(series, "vllm:num_preemptions_total")
    if preemptions is None:
        preemptions = _sum_metric(series, "vllm:num_preemptions")

    # Static cache configuration labels from vllm:cache_config_info.
    block_size: int | None = None
    enable_apc: bool | None = None
    raw_labels: dict[str, str] = {}
    config_samples = series.get("vllm:cache_config_info")
    if config_samples:
        raw_labels = dict(config_samples[0][0])
        bs_str = raw_labels.get("block_size")
        if bs_str is not None:
            try:
                block_size = int(float(bs_str))
            except ValueError:
                block_size = None
        enable_apc = _parse_bool_label(raw_labels.get("enable_prefix_caching"))

    return MetricsSnapshot(
        timestamp=ts,
        prefix_cache_hits=prefix_hits,
        prefix_cache_queries=prefix_queries,
        gpu_prefix_cache_hit_rate=gpu_hit_rate,
        kv_cache_usage_perc=kv_usage,
        num_preemptions=preemptions,
        block_size=block_size,
        enable_prefix_caching=enable_apc,
        source_version=source_version,
        raw_labels=raw_labels,
    )


def _counter_delta(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    if end < start:
        # Handle counter reset across server restart gracefully.
        return end
    return end - start


def compute_metrics_delta(
    start: MetricsSnapshot,
    end: MetricsSnapshot,
    peak_kv_usage: float | None = None,
) -> MetricsDelta:
    """Compute counter deltas and effective actual hit rate between two snapshots."""
    hits_delta = _counter_delta(start.prefix_cache_hits, end.prefix_cache_hits)
    queries_delta = _counter_delta(start.prefix_cache_queries, end.prefix_cache_queries)
    preemptions_delta = _counter_delta(start.num_preemptions, end.num_preemptions)

    actual_hit_rate: float | None = None
    if hits_delta is not None and queries_delta is not None and queries_delta > 0:
        actual_hit_rate = max(0.0, min(1.0, hits_delta / queries_delta))
    elif end.gpu_prefix_cache_hit_rate is not None:
        actual_hit_rate = max(0.0, min(1.0, end.gpu_prefix_cache_hit_rate))
    elif (
        end.prefix_cache_hits is not None
        and end.prefix_cache_queries is not None
        and end.prefix_cache_queries > 0
    ):
        actual_hit_rate = max(0.0, min(1.0, end.prefix_cache_hits / end.prefix_cache_queries))

    kv_candidates = [
        v
        for v in (peak_kv_usage, start.kv_cache_usage_perc, end.kv_cache_usage_perc)
        if v is not None and math.isfinite(v)
    ]
    resolved_peak = max(kv_candidates) if kv_candidates else None

    source_version = end.source_version if end.source_version != "unknown" else start.source_version
    return MetricsDelta(
        start_timestamp=start.timestamp,
        end_timestamp=end.timestamp,
        duration_seconds=max(0.0, end.timestamp - start.timestamp),
        hits_delta=hits_delta,
        queries_delta=queries_delta,
        actual_hit_rate=actual_hit_rate,
        preemptions_delta=preemptions_delta,
        peak_kv_cache_usage_perc=resolved_peak,
        block_size=end.block_size if end.block_size is not None else start.block_size,
        enable_prefix_caching=(
            end.enable_prefix_caching
            if end.enable_prefix_caching is not None
            else start.enable_prefix_caching
        ),
        source_version=source_version,
    )


def build_metrics_url(upstream: str) -> str:
    """Normalize an upstream base URL to its Prometheus ``/metrics`` endpoint."""
    base = upstream.strip().rstrip("/")
    if base.endswith("/metrics"):
        return base
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return f"{base}/metrics"


def fetch_metrics_sync(upstream: str, timeout: float = 5.0) -> MetricsSnapshot:
    """Synchronously scrape and parse a vLLM ``/metrics`` endpoint."""
    import httpx  # lazy dependency

    url = build_metrics_url(upstream)
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return parse_prometheus_metrics(resp.text)


async def fetch_metrics_async(
    upstream: str,
    client: Any | None = None,
    timeout: float = 5.0,
) -> MetricsSnapshot:
    """Asynchronously scrape and parse a vLLM ``/metrics`` endpoint."""
    import httpx  # lazy dependency

    url = build_metrics_url(upstream)
    if client is not None:
        resp = await client.get(url, timeout=timeout)
        resp.raise_for_status()
        return parse_prometheus_metrics(resp.text)
    async with httpx.AsyncClient(timeout=timeout) as temp_client:
        resp = await temp_client.get(url)
        resp.raise_for_status()
        return parse_prometheus_metrics(resp.text)
