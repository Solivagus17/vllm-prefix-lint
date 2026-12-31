# Installation Guide — `vllm-prefix-lint`

This guide covers installing, verifying, updating, and troubleshooting **`vllm-prefix-lint`** on Windows (PowerShell), macOS, and Linux.

---

## Prerequisites

- **Python:** `3.10` or newer (tested on Python `3.12`)
- **pip:** `21.3+` (recommended: upgrade via `python -m pip install --upgrade pip`)
- **Optional:** [`uv`](https://docs.astral.sh/uv/) for faster environment and package management
- **Optional:** `git` if installing from source

Check your Python and pip versions:

```bash
python --version
python -m pip --version
```

---

## 1. Install from Source (Recommended for This Workspace)

Clone or navigate into the `vllm-prefix-lint` repository, create a virtual environment, activate it, and install in editable mode.

### Windows (PowerShell)

```powershell
cd path\to\vllm-prefix-lint
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

> If PowerShell blocks `Activate.ps1`, run commands directly via `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\vllm-prefix-lint.exe`, or allow local scripts for the current session:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```

### macOS / Linux (bash or zsh)

```bash
cd path/to/vllm-prefix-lint
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

---

## 2. Optional Extras

The core install works completely offline with the zero-dependency `approx` tokenizer and SHA-256 block hashing. Add extras only when you need them:

| Extra | Packages Included | Purpose |
| --- | --- | --- |
| `hf` | `transformers>=4.44.0`, `tokenizers>=0.19.0` | Exact Hugging Face `AutoTokenizer` + `chat_template` support |
| `tiktoken` | `tiktoken>=0.7.0` | Local OpenAI `tiktoken` BPE encodings (`--model tiktoken:cl100k_base`) |
| `fast-hash` | `xxhash>=3.4.0` | Faster `xxh128` block hashing (`--hash-algo xxhash`) |
| `all` | `hf` + `tiktoken` + `fast-hash` | All optional tokenizer and hashing backends |
| `dev` | `pytest>=8.2.0`, `pytest-asyncio>=0.23.0`, `ruff>=0.5.0` | Running unit/E2E tests and linting |

Install one or more extras (keep quotes around brackets in zsh/PowerShell):

```bash
pip install -e ".[hf]"
pip install -e ".[tiktoken]"
pip install -e ".[fast-hash]"
pip install -e ".[all]"
pip install -e ".[dev]"
pip install -e ".[all,dev]"
```

> Optional packages are lazy-imported only when requested, so offline trace analysis and CI checks remain fast without them.

---

## 3. Alternative: Install with `uv`

If you use `uv`:

```bash
uv venv
uv pip install -e ".[dev]"
```

Run commands without activating the environment:

```bash
uv run vllm-prefix-lint demo
uv run pytest -v
```

---

## 4. Install Published Package (Once Released on PyPI)

```bash
pip install vllm-prefix-lint
pip install "vllm-prefix-lint[all]"
```

---

## 5. Verify Your Installation

Run the built-in CLI checks:

```bash
vllm-prefix-lint version
vllm-prefix-lint demo
vllm-prefix-lint analyze examples/agent_cache_buster.jsonl
vllm-prefix-lint analyze examples/healthy_rag.jsonl --fail-on MEDIUM
```

Verify CI exit-code behavior (expected exit code `1`):

```bash
# Windows (PowerShell)
vllm-prefix-lint analyze examples/agent_cache_buster.jsonl --fail-on HIGH
$LASTEXITCODE

# macOS / Linux
vllm-prefix-lint analyze examples/agent_cache_buster.jsonl --fail-on HIGH; echo $?
```

If you installed `.[dev]`, run the test suite and linter:

```bash
pytest -v
ruff check src tests
```

---

## 6. Connecting to a Live vLLM Server

Once installed, inspect your running vLLM instance's Prometheus `/metrics` endpoint:

```bash
vllm-prefix-lint inspect-metrics --upstream http://localhost:8000
```

Start the transparent streaming OpenAI-compatible proxy (and point your client base URL to `http://127.0.0.1:8088/v1`):

```bash
vllm-prefix-lint proxy \
  --upstream http://localhost:8000 \
  --host 127.0.0.1 \
  --port 8088 \
  --block-size 16 \
  --save-trace captured.jsonl
```

Diagnostic endpoints exposed by the proxy:

- `GET http://127.0.0.1:8088/lint/health`
- `GET http://127.0.0.1:8088/lint/report`
- `GET http://127.0.0.1:8088/lint/summary`
- `POST http://127.0.0.1:8088/lint/reset`

---

## 7. Upgrading & Uninstalling

### Upgrade editable install after pulling changes

```bash
git pull
pip install -e ".[dev]"
```

### Uninstall

```bash
pip uninstall vllm-prefix-lint
```

---

## 8. Troubleshooting

### `vllm-prefix-lint` command not found
Ensure your virtual environment is activated, or invoke the binary directly:
- **Windows:** `.\.venv\Scripts\vllm-prefix-lint.exe` or `.\.venv\Scripts\python.exe -m vllm_prefix_lint.cli`
- **macOS / Linux:** `.venv/bin/vllm-prefix-lint` or `.venv/bin/python -m vllm_prefix_lint.cli`

### `ModuleNotFoundError: No module named 'hatchling'`
Make sure `pip` has internet access to fetch build dependencies (`hatchling`). For offline installs where `hatchling` is already pre-installed in your environment, run:

```bash
pip install --no-build-isolation -e .
```

### `--hash-algo xxhash` falls back to `sha256`
Install the `fast-hash` extra:

```bash
pip install -e ".[fast-hash]"
```

### Hugging Face tokenizer fails on gated or custom-code models
- Install `.[hf]`.
- Authenticate via `huggingface-cli login` (or set `HF_TOKEN`) for gated repositories.
- Pass `--trust-remote-code` only for trusted model repositories that require custom tokenizer code.

### Proxy port `8088` is already in use
Pick another port with `--port`:

```bash
vllm-prefix-lint proxy --upstream http://localhost:8000 --port 8099
```

### Garbled Unicode block characters (`█`, `▓`, `░`) in legacy Windows `cmd.exe`
Use **Windows Terminal** or **PowerShell** with UTF-8 output (`chcp 65001`), or pass `--no-blocks` to hide the KV-Cache Block Map.
