# velo — Hermes Agent LLM Performance Plugin

`velo` is a lightweight, zero-dependency, updatable [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that measures and reports LLM performance metrics for every model call:

- **Generation throughput** (`tok/s`, strictly excluding TTFT on streaming calls, with speed-tier badge)
- **Tool-aware Time to First Token (TTFT)** in milliseconds (separating prior tool-call execution from final LLM TTFT)
- **Generation, tool, and total turn latency**
- **Token counts** (exact prompt/completion/total from OpenAI, Anthropic, and Gemini schemas — with automatic BPE-aware `~` fallback for local endpoints like vLLM/SGLang/llama.cpp that omit streaming `usage`)
- **Active model, provider, and endpoint**
- **`/velo` slash command** for live session & all-time model leaderboards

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

### Slash Command (`/velo`)

- `/velo` — Model performance leaderboard for the current session (falls back to JSONL history)
- `/velo last` — Detailed diagnostic breakdown of the most recent turn (`tok/s`, `ch/s`, TTFT, gen/tool/turn latency, exact vs estimated tokens)
- `/velo history` — All-time model comparison across `<HERMES_HOME>/plugin-data/velo/metrics.jsonl`
- `/velo reset` — Clear in-memory session stats without touching historical JSONL logs

## Architecture & Overhead

- **Zero dependencies & multi-agent safe:** Pure Python standard library with no `pyproject.toml` build backend, so `velo` can be enabled across any number of Hermes agents/profiles simultaneously with zero `uv lock` workspace collisions.
- **Hot-path overhead:** Streaming chunk hooks (`on_stream_delta`) only capture a monotonic `time.perf_counter()` timestamp on the first non-empty chunk and increment two integer counters — no disk I/O or JSON serialization on the token path.
- **Non-blocking JSONL logging:** Metrics records are enqueued via `queue.put_nowait()` to a bounded background daemon thread so slow disk I/O never skews latency measurements.
- **Upgrade isolation:** User settings live in `~/.hermes/config.yaml` (or `~/.hermes/plugin-data/velo/config.yaml`) and JSONL logs default to `~/.hermes/plugin-data/velo/metrics.jsonl` — completely outside the plugin code directory.

## Installation

### Option 1: Hermes CLI (Recommended)

```bash
hermes plugins install https://github.com/branttorious/hermes-plugin-velo.git --enable
```

### Option 2: Git Clone into Hermes Plugins Directory

```bash
git clone https://github.com/branttorious/hermes-plugin-velo.git ~/.hermes/plugins/velo
hermes plugins enable velo
```

On Windows PowerShell:

```powershell
git clone https://github.com/branttorious/hermes-plugin-velo.git "$HOME\.hermes\plugins\velo"
hermes plugins enable velo
```

## Configuration

`velo` declares its full `config_schema` in `plugin.yaml`, so settings render automatically in Hermes Desktop (*Settings → Plugins*) and can be configured under `plugins.entries.velo.settings` in `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - velo
  entries:
    velo:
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
        jsonl_log_path: ""            # defaults to ~/.hermes/plugin-data/velo/metrics.jsonl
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
| `jsonl_log_path` | `str` | `""` | Custom JSONL path (supports `~` and env vars). Blank uses `<HERMES_HOME>/plugin-data/velo/metrics.jsonl`. |
| `log_queue_maxsize` | `int` | `1024` | Bounded queue capacity for the background JSONL writer. |

### Environment Variable Overrides

Any setting can be overridden with `HERMES_VELO_<KEY>` (e.g. `HERMES_VELO_FOOTER_STYLE=compact`, `HERMES_VELO_SHOW_FOOTER=false`, `HERMES_VELO_JSONL_LOG_PATH=/tmp/bench.jsonl`).

## Updating `velo` Safely

Because user configuration (`~/.hermes/config.yaml`) and logs (`~/.hermes/plugin-data/velo/`) live outside the plugin directory and new config keys always fall back to defaults, upgrading never overwrites your settings or historical metrics:

- **Git-based installs (Linux / macOS):**
  ```bash
  ~/.hermes/plugins/velo/scripts/update.sh
  # or:
  git -C ~/.hermes/plugins/velo pull --ff-only
  ```
- **Git-based installs (Windows PowerShell):**
  ```powershell
  & "$HOME\.hermes\plugins\velo\scripts\update.ps1"
  ```
- **Native Hermes CLI (catalog installs):**
  ```bash
  hermes plugins update velo
  ```

## Development & Testing

```bash
# With pytest and PyYAML installed:
pytest -v

# Or zero-setup via uv:
uv run --with pytest --with pyyaml pytest -v
```
