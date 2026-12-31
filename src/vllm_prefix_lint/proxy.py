"""Transparent FastAPI + httpx streaming OpenAI-compatible pass-through proxy."""

import asyncio
import contextlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm_prefix_lint.analyzer import analyze_payloads
from vllm_prefix_lint.metrics import compute_metrics_delta, fetch_metrics_async
from vllm_prefix_lint.models import AnalysisReport, MetricsDelta, MetricsSnapshot
from vllm_prefix_lint.report import render_plain_text, render_report

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_CAPTURE_PATHS = frozenset({"chat/completions", "completions"})


def _filter_headers(
    headers: Any,
    *,
    drop_host: bool = False,
    drop_content_length: bool = False,
) -> dict[str, str]:
    """Strip RFC 7230 hop-by-hop headers (plus dynamic Connection tokens)."""
    connection_tokens: set[str] = set()
    for key, val in headers.items():
        if key.lower() == "connection":
            connection_tokens.update(tok.strip().lower() for tok in val.split(",") if tok.strip())

    filtered: dict[str, str] = {}
    for key, val in headers.items():
        low = key.lower()
        if low in _HOP_BY_HOP_HEADERS or low in connection_tokens:
            continue
        if drop_host and low == "host":
            continue
        if drop_content_length and low == "content-length":
            continue
        filtered[key] = val
    return filtered


def _normalize_upstream(upstream: str) -> str:
    base = upstream.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


@dataclass
class ProxyState:
    """Thread/async-safe runtime state for the pass-through lint proxy."""

    upstream: str
    model: str = "approx"
    block_size: int = 16
    max_kv_blocks: int | None = None
    hash_algo: str = "sha256"
    trust_remote_code: bool = False
    max_history: int = 1000
    save_trace: Path | None = None
    poll_interval: float = 5.0
    history: deque[dict[str, Any]] = field(init=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    trace_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    request_counter: int = 0
    start_snapshot: MetricsSnapshot | None = None
    latest_snapshot: MetricsSnapshot | None = None
    peak_kv_usage: float | None = None
    metrics_error: str | None = None
    poller_task: asyncio.Task[None] | None = None

    def __post_init__(self) -> None:
        self.upstream = _normalize_upstream(self.upstream)
        self.history = deque(maxlen=max(1, self.max_history))

    def record_snapshot(self, snap: MetricsSnapshot) -> None:
        if self.start_snapshot is None:
            self.start_snapshot = snap
        self.latest_snapshot = snap
        self.metrics_error = None
        if snap.kv_cache_usage_perc is not None and (
            self.peak_kv_usage is None or snap.kv_cache_usage_perc > self.peak_kv_usage
        ):
            self.peak_kv_usage = snap.kv_cache_usage_perc

    def current_metrics_delta(self) -> MetricsDelta | None:
        if self.start_snapshot is None or self.latest_snapshot is None:
            return None
        return compute_metrics_delta(
            self.start_snapshot,
            self.latest_snapshot,
            peak_kv_usage=self.peak_kv_usage,
        )

    async def capture_payload(self, body_bytes: bytes) -> None:
        """Best-effort capture of OpenAI POST JSON bodies without failing upstream traffic."""
        if not body_bytes:
            return
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return

        async with self.lock:
            self.request_counter += 1
            entry = dict(payload)
            entry.setdefault("request_id", f"proxy-{self.request_counter:04d}")
            entry.setdefault("timestamp", time.time())
            self.history.append(entry)

        if self.save_trace is not None:
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            async with self.trace_lock:
                try:
                    self.save_trace.parent.mkdir(parents=True, exist_ok=True)
                    with self.save_trace.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                except OSError:
                    # Never disrupt proxied traffic due to trace persistence errors.
                    pass

    async def build_report(self) -> AnalysisReport:
        async with self.lock:
            snapshot = list(self.history)
        return analyze_payloads(
            snapshot,
            model=self.model,
            block_size=self.block_size,
            max_kv_blocks=self.max_kv_blocks,
            hash_algo=self.hash_algo,
            trust_remote_code=self.trust_remote_code,
            metrics_delta=self.current_metrics_delta(),
        )

    async def reset(self) -> None:
        async with self.lock:
            self.history.clear()
            self.request_counter = 0
        self.start_snapshot = self.latest_snapshot
        self.peak_kv_usage = (
            self.latest_snapshot.kv_cache_usage_perc if self.latest_snapshot is not None else None
        )


def create_proxy_app(
    *,
    upstream: str = "http://localhost:8000",
    model: str = "approx",
    block_size: int = 16,
    max_kv_blocks: int | None = None,
    hash_algo: str = "sha256",
    trust_remote_code: bool = False,
    max_history: int = 1000,
    save_trace: str | Path | None = None,
    poll_interval: float = 5.0,
    print_report_on_shutdown: bool = True,
    transport: Any | None = None,
) -> Any:
    """Create the FastAPI transparent OpenAI-compatible pass-through proxy app."""
    import httpx  # lazy dependency
    from fastapi import FastAPI, Request  # lazy dependency
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse  # lazy

    state = ProxyState(
        upstream=upstream,
        model=model,
        block_size=block_size,
        max_kv_blocks=max_kv_blocks,
        hash_algo=hash_algo,
        trust_remote_code=trust_remote_code,
        max_history=max_history,
        save_trace=Path(save_trace) if save_trace is not None else None,
        poll_interval=max(0.2, float(poll_interval)),
    )

    async def _poll_metrics(client: httpx.AsyncClient) -> None:
        while True:
            try:
                snap = await fetch_metrics_async(state.upstream, client=client, timeout=5.0)
                state.record_snapshot(snap)
            except Exception as exc:
                state.metrics_error = str(exc)
            await asyncio.sleep(state.poll_interval)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=30.0)
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if transport is not None:
            client_kwargs["transport"] = transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            app.state.http_client = client
            # Take an initial snapshot if upstream is already reachable.
            try:
                initial = await fetch_metrics_async(state.upstream, client=client, timeout=3.0)
                state.record_snapshot(initial)
            except Exception as exc:
                state.metrics_error = str(exc)

            state.poller_task = asyncio.create_task(_poll_metrics(client))
            try:
                yield
            finally:
                if state.poller_task is not None:
                    state.poller_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await state.poller_task
                # Final scrape before computing shutdown diagnostics.
                with contextlib.suppress(Exception):
                    final_snap = await fetch_metrics_async(
                        state.upstream, client=client, timeout=3.0
                    )
                    state.record_snapshot(final_snap)
                if print_report_on_shutdown:
                    with contextlib.suppress(Exception):
                        report = await state.build_report()
                        if report.request_count > 0 or report.metrics_delta is not None:
                            render_report(report)

    app = FastAPI(
        title="vllm-prefix-lint proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.lint_state = state

    @app.get("/lint/health")
    async def lint_health() -> JSONResponse:
        async with state.lock:
            count = len(state.history)
        delta = state.current_metrics_delta()
        return JSONResponse(
            {
                "status": "ok",
                "upstream": state.upstream,
                "model": state.model,
                "block_size": state.block_size,
                "max_kv_blocks": state.max_kv_blocks,
                "captured_requests": count,
                "max_history": state.max_history,
                "metrics_connected": state.latest_snapshot is not None,
                "metrics_source_version": delta.source_version if delta else "unknown",
                "actual_hit_rate": delta.actual_hit_rate if delta else None,
                "metrics_error": state.metrics_error,
            }
        )

    @app.get("/lint/report")
    async def lint_report() -> JSONResponse:
        report = await state.build_report()
        return JSONResponse(report.to_dict())

    @app.get("/lint/summary")
    async def lint_summary() -> PlainTextResponse:
        report = await state.build_report()
        return PlainTextResponse(render_plain_text(report))

    @app.post("/lint/reset")
    async def lint_reset() -> JSONResponse:
        await state.reset()
        return JSONResponse({"status": "reset", "captured_requests": 0})

    @app.api_route(
        "/v1/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def proxy_v1(path: str, request: Request) -> StreamingResponse:
        client: httpx.AsyncClient = app.state.http_client
        body = await request.body()

        normalized_path = path.strip("/")
        if request.method == "POST" and normalized_path in _CAPTURE_PATHS:
            await state.capture_payload(body)

        target_url = f"{state.upstream}/v1/{path}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        fwd_headers = _filter_headers(
            request.headers,
            drop_host=True,
            drop_content_length=True,
        )

        upstream_req = client.build_request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            content=body if body else None,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
        resp_headers = _filter_headers(upstream_resp.headers, drop_content_length=True)

        async def _stream_body():
            try:
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            _stream_body(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    return app


def run_proxy(
    *,
    upstream: str = "http://localhost:8000",
    host: str = "127.0.0.1",
    port: int = 8088,
    model: str = "approx",
    block_size: int = 16,
    max_kv_blocks: int | None = None,
    hash_algo: str = "sha256",
    trust_remote_code: bool = False,
    max_history: int = 1000,
    save_trace: str | Path | None = None,
    poll_interval: float = 5.0,
) -> None:
    """Start the proxy server via uvicorn (lazy-imported)."""
    import uvicorn  # lazy dependency

    app = create_proxy_app(
        upstream=upstream,
        model=model,
        block_size=block_size,
        max_kv_blocks=max_kv_blocks,
        hash_algo=hash_algo,
        trust_remote_code=trust_remote_code,
        max_history=max_history,
        save_trace=save_trace,
        poll_interval=poll_interval,
        print_report_on_shutdown=True,
    )
    uvicorn.run(app, host=host, port=port)
