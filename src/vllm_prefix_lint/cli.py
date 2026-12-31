"""Typer CLI entry point for vllm-prefix-lint."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from vllm_prefix_lint import __version__
from vllm_prefix_lint.analyzer import analyze_payloads, analyze_trace_file, build_demo_payloads
from vllm_prefix_lint.metrics import fetch_metrics_sync
from vllm_prefix_lint.models import SEVERITY_RANK, Severity
from vllm_prefix_lint.report import export_json, render_metrics_snapshot, render_report

app = typer.Typer(
    name="vllm-prefix-lint",
    help=(
        "Automatic Prefix Caching (APC) hit-rate debugger, block-hash simulator, "
        "and transparent OpenAI-compatible proxy for vLLM."
    ),
    no_args_is_help=True,
    add_completion=False,
)
_console = Console()


def _parse_fail_on(value: str | None) -> Severity | None:
    if value is None:
        return None
    normalized = value.strip().upper()
    valid = {"CRITICAL", "HIGH", "MEDIUM"}
    if normalized not in valid:
        raise typer.BadParameter(
            f"Invalid --fail-on value '{value}'. Expected one of: CRITICAL, HIGH, MEDIUM."
        )
    return Severity(normalized)


@app.command()
def demo(
    block_size: Annotated[
        int,
        typer.Option("--block-size", min=1, help="KV-cache block size in tokens."),
    ] = 16,
) -> None:
    """Run an instant self-contained 12-request cache-buster demo."""
    payloads = build_demo_payloads()
    report = analyze_payloads(payloads, model="approx", block_size=block_size)
    render_report(report, console=_console, show_blocks=True)


@app.command()
def analyze(
    trace_file: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="JSONL or JSON array trace file."),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Tokenizer: 'approx', 'tiktoken[:enc]', or HF model ID.",
        ),
    ] = "approx",
    block_size: Annotated[
        int,
        typer.Option("--block-size", min=1, help="KV-cache block size in tokens."),
    ] = 16,
    max_kv_blocks: Annotated[
        int | None,
        typer.Option("--max-kv-blocks", min=0, help="Bounded LRU KV pool size in blocks."),
    ] = None,
    hash_algo: Annotated[
        str,
        typer.Option("--hash-algo", help="Block hash algorithm: 'sha256' or 'xxhash'."),
    ] = "sha256",
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional path to write full JSON report."),
    ] = None,
    no_blocks: Annotated[
        bool,
        typer.Option("--no-blocks", help="Hide the KV-cache block heatmap."),
    ] = False,
    fail_on: Annotated[
        str | None,
        typer.Option(
            "--fail-on",
            help="Exit 1 if any issue meets severity: CRITICAL|HIGH|MEDIUM.",
        ),
    ] = None,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code",
            help="Allow HF AutoTokenizer trust_remote_code.",
        ),
    ] = False,
) -> None:
    """Analyze an offline JSONL or JSON array trace for prefix cache busters."""
    threshold = _parse_fail_on(fail_on)
    try:
        report = analyze_trace_file(
            trace_file,
            model=model,
            block_size=block_size,
            max_kv_blocks=max_kv_blocks,
            hash_algo=hash_algo,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        _console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    render_report(report, console=_console, show_blocks=not no_blocks)

    if json_out is not None:
        saved = export_json(report, json_out)
        _console.print(f"[green]Saved JSON report to[/green] {saved}")

    if threshold is not None:
        limit_rank = SEVERITY_RANK[threshold]
        failing = [i for i in report.issues if SEVERITY_RANK[i.severity] <= limit_rank]
        if failing:
            _console.print(
                f"[bold red]Failing CI check:[/bold red] "
                f"{len(failing)} issue(s) at or above {threshold.value}."
            )
            raise typer.Exit(code=1)


@app.command()
def proxy(
    upstream: Annotated[
        str,
        typer.Option("--upstream", help="Target vLLM base URL."),
    ] = "http://localhost:8000",
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Bind port."),
    ] = 8088,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Tokenizer: 'approx', 'tiktoken[:enc]', or HF model ID.",
        ),
    ] = "approx",
    block_size: Annotated[
        int,
        typer.Option("--block-size", min=1, help="KV-cache block size in tokens."),
    ] = 16,
    max_kv_blocks: Annotated[
        int | None,
        typer.Option("--max-kv-blocks", min=0, help="Bounded LRU KV pool size in blocks."),
    ] = None,
    max_history: Annotated[
        int,
        typer.Option("--max-history", min=1, help="Rolling buffer size of captured requests."),
    ] = 1000,
    save_trace: Annotated[
        Path | None,
        typer.Option("--save-trace", help="Append captured requests to a JSONL file."),
    ] = None,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", min=0.2, help="Seconds between /metrics polls."),
    ] = 5.0,
) -> None:
    """Run the transparent streaming OpenAI-compatible pass-through proxy."""
    from vllm_prefix_lint.proxy import run_proxy

    _console.print(
        f"[bold cyan]Starting vllm-prefix-lint proxy[/bold cyan] on "
        f"http://{host}:{port} -> {upstream}"
    )
    _console.print(
        "[dim]Diagnostic endpoints: /lint/health  /lint/report  /lint/summary  /lint/reset[/dim]"
    )
    run_proxy(
        upstream=upstream,
        host=host,
        port=port,
        model=model,
        block_size=block_size,
        max_kv_blocks=max_kv_blocks,
        max_history=max_history,
        save_trace=save_trace,
        poll_interval=poll_interval,
    )


@app.command("inspect-metrics")
def inspect_metrics(
    upstream: Annotated[
        str,
        typer.Option("--upstream", help="Target vLLM base URL."),
    ] = "http://localhost:8000",
) -> None:
    """Scrape and display vLLM's Prometheus /metrics prefix-cache counters."""
    try:
        snapshot = fetch_metrics_sync(upstream)
    except Exception as exc:
        _console.print(f"[bold red]Failed to scrape {upstream}/metrics:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    render_metrics_snapshot(snapshot, upstream=upstream, console=_console)


@app.command()
def version() -> None:
    """Print the installed vllm-prefix-lint version."""
    _console.print(f"vllm-prefix-lint {__version__}")


if __name__ == "__main__":
    app()
