# vllm-prefix-lint

**Automatic Prefix Caching (APC) hit-rate debugger, vLLM V1 block-hash simulator, and transparent OpenAI-compatible pass-through proxy.**

**Author:** Sarthakk Anjariya &nbsp;|&nbsp; **License:** MIT (2026) &nbsp;|&nbsp; **Python:** >= 3.10 &nbsp;|&nbsp; **Blog:** [My KV Cache Has Trust Issues (Dev.to)](https://dev.to/solivagus17/my-kv-cache-has-trust-issues-5hb2)

Most LLM observability only tells you ***that*** your prefix cache hit rate dropped (a single Prometheus ratio: `hits / queries`). You are left guessing why.

**`vllm-prefix-lint` tells you *which token*, *which OpenAI JSON field*, *how much prefill compute you can reclaim*, and *whether to blame your prompt or vLLM*.**

<p align="center">
  <img src="assets/demo.png" alt="vllm-prefix-lint demo output showing summary panel, critical issues, and KV-cache block heatmap" width="855" />
</p>

---

## Why `vllm-prefix-lint`?

| Capability | Standard `/metrics` | `vllm-prefix-lint` |
| --- | --- | --- |
| Shows cache hit rate dropped | Yes | Yes (Oracle, bounded LRU, and live `/metrics`) |
| Reproduces vLLM V1 chained block hashing & `cache_salt` (block 0 only) | No | **Yes** (`sha256` / `xxh128`, unhashed partial tails) |
| Pinpoints exact token & OpenAI JSON field (`tools[i]`, `messages[i].content`, etc.) | No | **Yes** (`FieldSpan` provenance, never sorts `tools[]` keys) |
| Quantifies recoverable prefill tokens & warm-TTFT speedup | No | **Yes** (two-pass LCP + post-divergence recovery) |
| Separates **app/prompt bugs** from **engine/eviction/routing bugs** | No | **Yes** (`BlameVerdict` comparing theoretical vs. LRU vs. `/metrics`) |
| Works offline with zero GPU / gates CI pipelines | No | **Yes** (`approx` default tokenizer + `--fail-on`) |

---

## Architecture

```mermaid
flowchart LR
    C["OpenAI Client / Agent"] --> P["vllm-prefix-lint proxy<br/>(FastAPI + httpx aiter_raw)"]
    P --> U["vLLM / Ollama<br/>(/v1/chat/completions)"]
    U -. "Background poll" .-> M["/metrics Scraper<br/>(V1 _total, unsuffixed, V0)"]
    T["Offline Trace<br/>(JSONL / JSON Array)"] --> TOK
    P --> TOK["Tokenizer & FieldSpan<br/>(approx | tiktoken | HF)"]
    TOK --> SIM["Chained Block-Hash Sim<br/>(Oracle vs. LRU)"]
    TOK --> DIFF["Two-Pass Diff Engine<br/>(LCP + Recovery Alignment)"]
    SIM --> RULES["8 Diagnostic Rules<br/>& Blame Attribution"]
    DIFF --> RULES
    M --> RULES
    RULES --> OUT["Rich Report + Block Heatmap<br/>JSON Export | /lint/* | CI Exit Code"]
```

---

## Live Validation Findings (`qwen3:4b` via Ollama)

`vllm-prefix-lint` was tested live as an inline streaming proxy against **`qwen3:4b`** served via Ollama (`http://localhost:11434`).

**Test setup:**
- **Upstream:** `qwen3:4b` via Ollama (OpenAI-compatible `/v1/chat/completions`)
- **Proxy config:** `--block-size 16 --model approx`
- **Workload:** 3 sequential requests (`162` tokens each, `486` total tokens) with a live ISO-8601 timestamp and `req_` ID prepended inside `messages[0].content` ahead of a shared SRE system prompt, followed by a clean static-prefix run (`6` requests, `792` tokens).

**Observed output (broken prefix run):**

| Metric | Value |
| --- | --- |
| Requests / Total Tokens | `3` requests (`486` tokens, `10` full blocks + `2` tail tokens each) |
| Theoretical Hit Rate (Oracle) | **`6.6%`** (`32 / 486` tokens — only block 0 reused before divergence) |
| Potential Hit Rate (after fix) | **`52.7%`** (`256 / 486` tokens across this 3-request cold-start window) |
| Est. Prefill Saved | **`224 tokens (46.1%)`** |
| Est. Warm-TTFT Speedup | **`1.71x`** (modeled with 15% non-prefill overhead) |
| Issues Flagged | `CRITICAL` **`TIMESTAMP_IN_PREFIX`** & `CRITICAL` **`UUID_OR_ID_IN_PREFIX`** |
| Offending Field | `messages[0].content` (exact timestamps & `req_00001`–`req_00003` extracted) |
| Diagnosis Verdict | **`APP / PROMPT BUG`** |

**Key findings:**
- **Chained hashing amplified a tiny prefix edit into a near-total miss:** requests 2 and 3 matched only block 0 (`9.9%` per request, `16 / 162` tokens) and missed all remaining 9 full blocks because the timestamp and `req_` ID mutated block 1.
- **Deduplicated savings math:** both `TIMESTAMP_IN_PREFIX` and `UUID_OR_ID_IN_PREFIX` sat in the same prefix span (`224` reclaimable tokens each); the summary panel deduplicated them instead of double-counting `448` tokens.
- **Clean static prefix recovered immediately:** removing the timestamp and `req_` ID eliminated every issue, raised overall hit rate to **`72.7%`** across 6 requests (`proxy-0001` cold-start `0.0%`, `proxy-0002`–`0003` at `72.7%`), and hit **`97.0%`** on repeated turns (`proxy-0004`–`0006`).
- **Graceful non-vLLM fallback:** Ollama does not expose vLLM's Prometheus `/metrics` endpoint, so `Actual vLLM Hit Rate` reported `n/a (no /metrics)` without interrupting proxied traffic.

> **Transparency note:** This live proxy test used **`qwen3:4b` on Ollama** with the default **`approx`** tokenizer (so `Actual vLLM Hit Rate` from Prometheus `/metrics` was `n/a`). When pointed at a vLLM server with `--model Qwen/Qwen3-4B` (via the `[hf]` extra), `vllm-prefix-lint` additionally compares theoretical vs. actual `/metrics` hit rates, peak KV-cache occupancy, and preemption deltas.

### Before — Volatile Timestamp + Request ID in System Prompt (`6.6%` hit rate)

<p align="center">
  <img src="assets/qwen3-before.png" alt="Before: live qwen3:4b run showing 6.6% hit rate with TIMESTAMP_IN_PREFIX and UUID_OR_ID_IN_PREFIX issues" width="100%" />
</p>

### After — Clean Static Prefix (`72.7%` overall, `97.0%` warm, `0` issues)

<p align="center">
  <img src="assets/qwen3-after.png" alt="After: live qwen3:4b run with clean static prefix showing 72.7% overall and 97.0% warm hit rate with zero issues" width="100%" />
</p>

---

## Features

- **vLLM V1 Chained Block-Hash Simulator** — Mirrors `KVCacheManager` with configurable `block_size` (default `16`), chained `sha256` or `xxhash` (`xxh128` with `sha256` fallback), `cache_salt` injected into **block 0 only**, unhashed partial tail blocks, and contiguous hit enforcement from block 0.
- **Dual Oracle vs. LRU KV Pool Simulation** — Compares an infinite-capacity Oracle cache (`theoretical_hit_rate`) against a bounded LRU pool (`lru_hit_rate`, `eviction_lost_blocks`).
- **Three Tokenizer Backends + Field Provenance** — Zero-dependency deterministic `approx` backend (default), `tiktoken` / `tiktoken:<encoding>`, and Hugging Face `AutoTokenizer` with `apply_chat_template` + offset mapping. Tracks exact `FieldSpan` mappings back to `tools[i]`, `messages[i].content`, `messages[i].tool_calls`, or `prompt`. Never sorts `tools[]` keys during rendering so non-deterministic schemas break hashes just like production.
- **Two-Pass LCP + Post-Divergence Recovery Diff Engine** — Pairs each request with its closest prior neighbor inside a lookback window, finds exact LCP divergence, trims trailing chat-template suffixes, and runs `SequenceMatcher` on post-divergence tails to quantify block-aligned `reclaimable_tokens`.
- **8 Diagnostic Cache-Buster Rules** — Flags timestamps, UUIDs/IDs, dynamic prefix divergence, unsorted tool schemas, `cache_salt` fragmentation, short-prompt / large-block alignment waste, multi-turn history drift, and LRU / `/metrics` engine-vs-theoretical gaps with clear blame attribution.
- **Prometheus `/metrics` Parser & Scrapers** — Supports vLLM V1 (`_total` and unsuffixed) and V0 gauges, `vllm:cache_config_info` labels, and delta computation across proxy sessions.
- **Transparent Streaming OpenAI Proxy** — FastAPI + `httpx` streaming pass-through proxy with `aiter_raw()`, hop-by-hop header stripping, optional trace capture (`--save-trace`), background `/metrics` polling, `/lint/*` diagnostic endpoints, and full Rich report on shutdown.
- **Rich Terminal Report & KV-Cache Block Heatmap** — Renders summary metrics, warm-TTFT speedup estimates, issue panels with offending field paths and fixes, and color-coded block maps (`█` hit, `█` miss, `▓` evicted, `░` partial tail).

---

## Installation

See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) for platform-specific setup (Windows PowerShell, macOS, Linux, `uv`, and troubleshooting).

Quick install:

```bash
pip install -e .
```

Optional extras (lazy-imported only when used):

```bash
pip install -e ".[hf]"        # Hugging Face AutoTokenizer + chat templates
pip install -e ".[tiktoken]"  # tiktoken BPE backend
pip install -e ".[fast-hash]" # xxhash (xxh128) block hashing
pip install -e ".[all]"       # All optional backends
```

---

## Quick Start

### 1. Run the built-in self-contained demo

```bash
vllm-prefix-lint demo
vllm-prefix-lint demo --block-size 32
```

### 2. Analyze offline JSONL or JSON traces

```bash
vllm-prefix-lint analyze examples/agent_cache_buster.jsonl
vllm-prefix-lint analyze examples/multiturn_drift.jsonl --block-size 16
vllm-prefix-lint analyze examples/healthy_rag.jsonl --max-kv-blocks 64 --json-out report.json
```

Gate CI builds on severe cache regressions:

```bash
vllm-prefix-lint analyze examples/agent_cache_buster.jsonl --no-blocks --fail-on HIGH
vllm-prefix-lint analyze examples/healthy_rag.jsonl --no-blocks --fail-on MEDIUM
```

<p align="center">
  <img src="assets/ci-gate.png" alt="CI gate failing on agent_cache_buster.jsonl with EXIT=1 and passing on healthy_rag.jsonl with EXIT=0" width="672" />
</p>

Use a Hugging Face tokenizer or `tiktoken` encoding:

```bash
vllm-prefix-lint analyze trace.jsonl --model Qwen/Qwen3-4B
vllm-prefix-lint analyze trace.jsonl --model tiktoken:cl100k_base --hash-algo xxhash
```

### 3. Run the transparent streaming proxy

```bash
vllm-prefix-lint proxy \
  --upstream http://localhost:8000 \
  --host 127.0.0.1 \
  --port 8088 \
  --block-size 16 \
  --save-trace captured.jsonl
```

Point your OpenAI client at `http://127.0.0.1:8088/v1`. Diagnostic endpoints:

- `GET /lint/health` — Proxy health, captured request count, upstream metrics status
- `GET /lint/report` — Full JSON diagnostic report
- `GET /lint/summary` — Plain-text rendered Rich report
- `POST /lint/reset` — Clear captured history and reset baseline metrics

On shutdown (`Ctrl+C`), the proxy prints the full Rich diagnostic report.

### 4. Inspect a live vLLM `/metrics` endpoint

```bash
vllm-prefix-lint inspect-metrics --upstream http://localhost:8000
```

---

## Diagnostic Rules

| Rule ID | What It Detects |
| --- | --- |
| `TIMESTAMP_IN_PREFIX` | ISO-8601 timestamps, `HH:MM:SS`, or Unix epochs inside divergent prefix spans |
| `UUID_OR_ID_IN_PREFIX` | UUIDs or `req_`/`session_`/`trace_` identifiers inside divergent prefix spans |
| `DYNAMIC_PREFIX_DIVERGENCE` | General early prefix divergence followed by substantial identical downstream tokens |
| `UNSORTED_TOOL_SCHEMAS` | Non-deterministic `tools[]` order or JSON key order across requests |
| `CACHE_SALT_FRAGMENTATION` | ≥80% of salted requests carry unique `cache_salt` values |
| `PROMPT_SHORTER_THAN_BLOCK_SIZE` | Prompts shorter than `block_size` (critical for hybrid Mamba/attention block sizes ≥64) |
| `LARGE_BLOCK_ALIGNMENT_WASTE` | >35% of prompt tokens wasted in unhashed partial tail blocks |
| `MULTITURN_HISTORY_DRIFT` | Earlier `messages[1+]` mutated across multi-turn conversations (`len(messages) >= 3`) |
| `KV_CACHE_EVICTION_THRASHING` | Bounded LRU cache materially trails infinite Oracle cache |
| `ENGINE_APC_DISABLED` | vLLM `/metrics` reports `enable_prefix_caching="False"` |
| `ENGINE_VS_THEORETICAL_GAP` | Actual vLLM `/metrics` hit rate trails theoretical hit rate by ≥15 percentage points |

---

## Example Traces

Bundled in `examples/`:

- `examples/agent_cache_buster.jsonl` — 10 requests with timestamp + UUID in system prompt and alternating tool order
- `examples/multiturn_drift.jsonl` — 6 multi-turn requests where an earlier user turn mutates each turn
- `examples/healthy_rag.jsonl` — 10 requests with a clean static prefix and dynamic question at the end

---

## Author & License

- **Author:** Sarthakk Anjariya
- **License:** [MIT License](LICENSE) © 2026 Sarthakk Anjariya
