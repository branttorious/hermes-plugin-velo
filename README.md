# tach — Hermes Agent LLM Performance Plugin

`tach` is a lightweight, zero-dependency, updatable [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that measures and reports LLM performance metrics for every model call:

- **Generation throughput** (`tok/s`, strictly excluding TTFT on streaming calls, with speed-tier badge)
- **Tool-aware Time to First Token (TTFT)** in milliseconds (separating prior tool-call execution from final LLM TTFT!)
- **Generation, tool, and total turn latency**
- **Token counts** (exact prompt/completion/total from OpenAI, Anthropic, and Gemini schemas — with automatic BPE-aware `~` fallback for local endpoints like vLLM/SGLang/llama.cpp that omit streaming `usage`)
- **Active model, provider, and endpoint**
- **`/tach` slash command** for live session & all-time model leaderboards

### Footer Styles

**`rich` (default):**
> ⚡ **`64.2 tok/s`** · `TTFT 180ms` · `312 tok` · `5.0s` · *`deepseek-flash`*

On multi-step turns with tool calls:
> 🚀 **`~49.5 tok/s`** · `TTFT 420ms` · `~292 tok` · `gen 5.9s` · `tools 40.4s (2)` · `turn 47.2s` · *`deepseek-flash`*

**`compact`:**
```text
42.8 tok/s | TTFT 180ms | 312 tok | 7.5s
```

**`minimal`:**
```text
🚀 42.8 tok/s · 180ms · 312 tok
```

### Slash Command (`/tach`)

- `/tach` — Model performance leaderboard for the current session (falls back to JSONL history)
- `/tach last` — Detailed diagnostic breakdown of the most recent turn (`tok/s`, `ch/s`, TTFT, gen/tool/turn latency, exact vs estimated tokens)
- `/tach history` — All-time model comparison across `<HERMES_HOME>/plugin-data/tach/metrics.jsonl`
- `/tach reset` — Clear in-memory session stats without touching historical JSONL logs

## Architecture & Overhead

- **Hot-path overhead:** Streaming chunk hooks (`on_stream_delta`) only capture a monotonic `time.perf_counter()` timestamp on the first non-empty chunk and increment two integer counters — no disk I/O or JSON serialization on the token path.
- **Non-blocking JSONL logging:** Metrics records are enqueued via `queue.put_nowait()` to a bounded background daemon thread so slow disk I/O never skews latency measurements.
- **Upgrade isolation:** User settings live in `~/.hermes/config.yaml` (or `~/.hermes/plugin-data/tach/config.yaml`) and JSONL logs default to `~/.hermes/plugin-data/tach/metrics.jsonl` — completely outside the plugin code directory.

## Installation

### Option 1: Hermes CLI (Recommended)

```bash
hermes plugins install https://github.com/branttorious/hermes-plugin-velo.git --enable
```

### Option 2: Git Clone into Hermes Plugins Directory

```bash
git clone https://github.com/branttorious/hermes-plugin-velo.git ~/.hermes/plugins/tach
hermes plugins enable tach
```

On Windows PowerShell:

```powershell
git clone https://github.com/branttorious/hermes-plugin-velo.git "$HOME\.hermes\plugins\tach"
hermes plugins enable tach
```

### Option 3: Editable / Package Install (Development)

```bash
pip install -e ".[dev]"
```

## Configuration

`tach` declares its full `config_schema` in `plugin.yaml`, so settings render automatically in Hermes Desktop (*Settings → Plugins*) and can be configured under `plugins.entries.tach.settings` in `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - tach
  entries:
    tach:
      settings:
        enabled: true
        show_footer: true
        footer_style: rich            # rich | compact | minimal
        show_speed_icon: true
        footer_prefix: "\n\n"
        include_model_in_footer: true
        include_token_breakdown: false
        estimate_tokens_fallback: true
        jsonl_log_enabled: true
        jsonl_log_path: ""            # defaults to ~/.hermes/plugin-data/tach/metrics.jsonl
        log_queue_maxsize: 1024
```

### Configuration Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | Master toggle for collecting and reporting metrics. |
| `show_footer` | `bool` | `true` | Append performance telemetry footer to each assistant response. |
| `footer_style` | `enum` | `"rich"` | Visual preset: `rich`, `compact`, or `minimal`. |
| `show_speed_icon` | `bool` | `true` | Show speed-tier badge (`⚡` ≥60, `🚀` ≥30, `🟢` ≥12, `🟡` ≥5, `🐢` <5 tok/s). |
| `footer_prefix` | `str` | `"\n\n"` | Separator inserted before the footer line. |
| `include_model_in_footer` | `bool` | `true` | Show active model (and non-generic provider) in the footer. |
| `include_token_breakdown` | `bool` | `false` | Show `prompt in / completion out (total tok)` instead of compact output tokens. |
| `estimate_tokens_fallback` | `bool` | `true` | Estimate output tokens (prefixed with `~`) when a provider omits usage metadata. |
| `jsonl_log_enabled` | `bool` | `true` | Enable append-only JSONL logging for comparing models/endpoints over time. |
| `jsonl_log_path` | `str` | `""` | Custom JSONL path (supports `~` and env vars). Blank uses `<HERMES_HOME>/plugin-data/tach/metrics.jsonl`. |
| `log_queue_maxsize` | `int` | `1024` | Bounded queue capacity for the background JSONL writer. |

### Environment Variable Overrides

Any setting can be overridden with `HERMES_TACH_<KEY>` (e.g. `HERMES_TACH_FOOTER_STYLE=compact`, `HERMES_TACH_SHOW_FOOTER=false`, `HERMES_TACH_JSONL_LOG_PATH=/tmp/bench.jsonl`).

## Updating `tach` Safely

Because user configuration (`~/.hermes/config.yaml`) and logs (`~/.hermes/plugin-data/tach/`) live outside the plugin directory and new config keys always fall back to defaults, upgrading never overwrites your settings or historical metrics:

- **Git-based installs (Linux / macOS):**
  ```bash
  ~/.hermes/plugins/tach/scripts/update.sh
  # or:
  git -C ~/.hermes/plugins/tach pull --ff-only
  ```
- **Git-based installs (Windows PowerShell):**
  ```powershell
  & "$HOME\.hermes\plugins\tach\scripts\update.ps1"
  ```
- **Native Hermes CLI (catalog installs):**
  ```bash
  hermes plugins update tach
  ```

## Development & Testing

```bash
# With pytest installed:
pytest -v

# Or zero-setup via uv:
uv run --extra dev pytest -v
```
