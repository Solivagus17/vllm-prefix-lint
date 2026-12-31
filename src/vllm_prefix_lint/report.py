"""Rich terminal reporting, KV-cache block heatmap, plain-text renderer, and JSON export."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from vllm_prefix_lint.models import (
    AnalysisReport,
    BlockStatus,
    LintIssue,
    MetricsSnapshot,
    Severity,
)

_SEVERITY_STYLE: dict[Severity, str] = {
    Severity.CRITICAL: "bold white on red",
    Severity.HIGH: "bold red",
    Severity.MEDIUM: "bold yellow",
    Severity.INFO: "bold cyan",
}
_BORDER_STYLE: dict[Severity, str] = {
    Severity.CRITICAL: "red",
    Severity.HIGH: "bright_red",
    Severity.MEDIUM: "yellow",
    Severity.INFO: "cyan",
}
_VERDICT_STYLE: dict[str, str] = {
    "healthy": "bold green",
    "app_prompt": "bold red",
    "engine_config": "bold white on red",
    "engine_eviction": "bold yellow",
    "engine_routing_or_other": "bold yellow",
    "mixed": "bold magenta",
}


def _truncate(text: str, limit: int = 120) -> str:
    compact = text.replace("\r", " ").replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _build_summary_panel(report: AnalysisReport) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column()
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column()

    hash_label = report.hash_algo
    if report.metadata.get("hash_fallback_used"):
        hash_label = f"{report.hash_algo} (xxhash fallback)"

    grid.add_row(
        "Model / Tokenizer:",
        report.model,
        "Requests:",
        f"{report.request_count} ({report.total_tokens:,} tokens)",
    )
    grid.add_row(
        "Block Size:",
        f"{report.block_size} tokens",
        "Hash Algo:",
        hash_label,
    )

    theo_str = f"{report.theoretical_hit_rate:.1%}"
    lru_str = (
        f"{report.lru_hit_rate:.1%} (cap={report.max_kv_blocks})"
        if report.lru_hit_rate is not None
        else "n/a (unbounded)"
    )
    actual_str = (
        f"{report.actual_hit_rate:.1%}"
        if report.actual_hit_rate is not None
        else "n/a (no /metrics)"
    )
    potential_str = f"{report.potential_hit_rate:.1%}"

    grid.add_row(
        "Theoretical Hit Rate:",
        Text(theo_str, style="bold"),
        "LRU Hit Rate:",
        lru_str,
    )
    grid.add_row(
        "Actual vLLM Hit Rate:",
        actual_str,
        "Potential Hit Rate:",
        Text(potential_str, style="bold green"),
    )
    grid.add_row(
        "Est. Prefill Saved:",
        f"{report.reclaimable_tokens:,} tokens ({report.estimated_prefill_saved_pct:.1%})",
        "Est. Warm-TTFT Speedup:",
        Text(f"{report.estimated_warm_ttft_speedup:.2f}x", style="bold green"),
    )

    if report.metrics_delta is not None:
        md = report.metrics_delta
        peak = (
            f"{md.peak_kv_cache_usage_perc:.1%}"
            if md.peak_kv_cache_usage_perc is not None
            else "n/a"
        )
        preempt = f"{md.preemptions_delta:.0f}" if md.preemptions_delta is not None else "n/a"
        apc = (
            "enabled"
            if md.enable_prefix_caching is True
            else ("disabled" if md.enable_prefix_caching is False else "unknown")
        )
        grid.add_row(
            "vLLM /metrics:",
            f"{md.source_version} (APC={apc})",
            "Peak KV / Preemptions:",
            f"{peak} / {preempt}",
        )

    verdict_style = _VERDICT_STYLE.get(report.blame_verdict.category, "bold")
    verdict_line = Text()
    verdict_line.append("Diagnosis Verdict: ", style="bold")
    verdict_line.append(f" {report.blame_verdict.label} ", style=verdict_style)
    verdict_line.append(f" — {report.blame_verdict.summary}")

    return Panel(
        Group(grid, Text(""), verdict_line),
        title="[bold]vllm-prefix-lint Diagnostic Report[/bold]",
        border_style="blue",
        padding=(1, 2),
    )


def _build_issue_panel(issue: LintIssue, index: int) -> Panel:
    badge_style = _SEVERITY_STYLE.get(issue.severity, "bold")
    border_style = _BORDER_STYLE.get(issue.severity, "white")

    header = Text()
    header.append(f" {issue.severity.value} ", style=badge_style)
    header.append(f"  {issue.rule_id}", style="bold")
    header.append(f"  —  {issue.title}")

    lines: list[Text] = [Text(issue.description)]

    meta = Text()
    meta.append("Offending field: ", style="bold cyan")
    meta.append(issue.field_path, style="bold magenta")
    meta.append("   |   Reclaimable: ", style="bold cyan")
    meta.append(f"{issue.reclaimable_tokens:,} tokens")
    meta.append("   |   Affected: ", style="bold cyan")
    meta.append(f"{len(issue.affected_requests)} req(s)")
    lines.append(meta)

    if issue.example_a or issue.example_b:
        ex_a = Text()
        ex_a.append("  Sample A: ", style="dim")
        ex_a.append(_truncate(issue.example_a))
        ex_b = Text()
        ex_b.append("  Sample B: ", style="dim")
        ex_b.append(_truncate(issue.example_b))
        lines.extend([ex_a, ex_b])

    if issue.fix_suggestion:
        fix = Text()
        fix.append("Fix: ", style="bold green")
        fix.append(issue.fix_suggestion)
        lines.append(fix)

    return Panel(
        Group(*lines),
        title=header,
        title_align="left",
        subtitle=f"[dim]Issue #{index}[/dim]",
        subtitle_align="right",
        border_style=border_style,
        padding=(0, 1),
    )


def _build_block_map_panel(
    report: AnalysisReport,
    max_rows: int = 40,
    max_blocks_per_row: int = 64,
) -> Panel:
    legend = Text()
    legend.append("█", style="green")
    legend.append(" hit   ")
    legend.append("█", style="red")
    legend.append(" miss   ")
    legend.append("▓", style="yellow")
    legend.append(" evicted   ")
    legend.append("░", style="dim")
    legend.append(f" partial tail   (1 cell = {report.block_size} tok)")

    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold", no_wrap=True)
    table.add_column(justify="right", style="cyan", no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(justify="right", style="dim", no_wrap=True)

    requests = report.sim_summary.requests
    shown = requests[:max_rows]
    for req in shown:
        bar = Text()
        blocks_to_draw = req.blocks[:max_blocks_per_row]
        for blk in blocks_to_draw:
            status = blk.status
            if status == BlockStatus.HIT:
                bar.append("█", style="green")
            elif status == BlockStatus.EVICTED:
                bar.append("▓", style="yellow")
            elif status == BlockStatus.PARTIAL:
                bar.append("░", style="dim")
            else:
                bar.append("█", style="red")
        if len(req.blocks) > max_blocks_per_row:
            bar.append(f"…(+{len(req.blocks) - max_blocks_per_row})", style="dim")

        hit_pct = req.lru_hit_rate if report.max_kv_blocks is not None else req.oracle_hit_rate
        table.add_row(
            req.request_id,
            f"{hit_pct:5.1%}",
            bar,
            f"{req.total_tokens:,} tok",
        )

    items = [legend, Text(""), table]
    if len(requests) > max_rows:
        items.append(
            Text(f"… {len(requests) - max_rows} additional request(s) omitted.", style="dim")
        )

    return Panel(
        Group(*items),
        title="[bold]KV-Cache Block Map[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


def render_report(
    report: AnalysisReport,
    console: Console | None = None,
    show_blocks: bool = True,
) -> None:
    """Render the full Rich diagnostic report to the given console."""
    out = console if console is not None else Console()
    out.print(_build_summary_panel(report))

    if report.issues:
        for idx, issue in enumerate(report.issues, start=1):
            out.print(_build_issue_panel(issue, idx))
    else:
        out.print(
            Panel(
                "[bold green]No prefix cache-busting issues detected.[/bold green]",
                border_style="green",
            )
        )

    if show_blocks and report.sim_summary.requests:
        out.print(_build_block_map_panel(report))


def render_plain_text(
    report: AnalysisReport,
    show_blocks: bool = True,
    width: int = 100,
) -> str:
    """Render the Rich report as plain text without ANSI color codes."""
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=width)
    render_report(report, console=console, show_blocks=show_blocks)
    return buf.getvalue()


def render_metrics_snapshot(
    snapshot: MetricsSnapshot,
    upstream: str,
    console: Console | None = None,
) -> None:
    """Render a single scraped vLLM /metrics snapshot as a Rich table."""
    out = console if console is not None else Console()
    table = Table(title=f"vLLM /metrics — {upstream}", show_header=True, header_style="bold cyan")
    table.add_column("Metric / Field")
    table.add_column("Value")

    hit_rate = (
        f"{snapshot.prefix_cache_hits / snapshot.prefix_cache_queries:.1%}"
        if (
            snapshot.prefix_cache_hits is not None
            and snapshot.prefix_cache_queries is not None
            and snapshot.prefix_cache_queries > 0
        )
        else (
            f"{snapshot.gpu_prefix_cache_hit_rate:.1%}"
            if snapshot.gpu_prefix_cache_hit_rate is not None
            else "n/a"
        )
    )
    table.add_row("Metrics Format", snapshot.source_version)
    apc_str = (
        str(snapshot.enable_prefix_caching)
        if snapshot.enable_prefix_caching is not None
        else "n/a"
    )
    bs_str = str(snapshot.block_size) if snapshot.block_size is not None else "n/a"
    hits_str = (
        f"{snapshot.prefix_cache_hits:,.0f}"
        if snapshot.prefix_cache_hits is not None
        else "n/a"
    )
    queries_str = (
        f"{snapshot.prefix_cache_queries:,.0f}"
        if snapshot.prefix_cache_queries is not None
        else "n/a"
    )
    table.add_row("enable_prefix_caching", apc_str)
    table.add_row("block_size", bs_str)
    table.add_row("prefix_cache_hits", hits_str)
    table.add_row("prefix_cache_queries", queries_str)
    table.add_row("Cumulative Hit Rate", hit_rate)
    kv_str = (
        f"{snapshot.kv_cache_usage_perc:.1%}"
        if snapshot.kv_cache_usage_perc is not None
        else "n/a"
    )
    table.add_row("kv_cache_usage_perc", kv_str)
    table.add_row(
        "num_preemptions",
        f"{snapshot.num_preemptions:,.0f}" if snapshot.num_preemptions is not None else "n/a",
    )
    out.print(table)


def export_json(report: AnalysisReport, path: str | Path) -> Path:
    """Write the JSON representation of an analysis report to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
