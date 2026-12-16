# tach — Hermes Agent LLM Performance Plugin

`tach` is a lightweight, zero-dependency, updatable [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that measures and reports LLM performance metrics for every model call:

- **Time to First Token (TTFT)** in milliseconds (when streaming)
- **Generation throughput** (`tok/s`, strictly excluding TTFT on streaming calls)
- **Total latency** in milliseconds
- **Token counts** (prompt, completion, and total tokens — normalized across OpenAI, Anthropic, and Gemini schemas)
- **Active model, provider, and endpoint**

Example compact footer appended to each assistant response (toggleable):

```text
42.8 tok/s | TTFT 180ms | 312 tok | 7.3s
```

## Architecture & Overhead

- **Hot-path overhead:** Streaming chunk hooks (`on_stream_delta`) only capture a monotonic `time.perf_counter()` timestamp on the first non-empty chunk and increment two integer counters — no disk I/O, no JSON serialization, and no heavy allocations on the token path.
- **Non-blocking JSONL logging:** When enabled, metrics records are enqueued via `queue.put_nowait()` to a bounded background daemon writer thread so slow disk I/O never skews latency measurements.
- **Upgrade isolation:** User settings live in `~/.hermes/config.yaml` (or `~/.hermes/plugin-data/tach/config.yaml`) and JSONL metrics default to `~/.hermes/plugin-data/tach/metrics.jsonl` — completely outside the plugin code directory.

## Installation

### Option 1: Git Clone into Hermes Plugins Directory (Recommended)

```bash
git clone https://github.com/branttorious/hermes-plugin-velo.git ~/.hermes/plugins/tach
hermes plugins enable tach
```

On Windows PowerShell:

```powershell
git clone https://github.com/branttorious/hermes-plugin-velo.git "$HOME\.hermes\plugins\tach"
hermes plugins enable tach
```

### Option 2: Hermes Plugin Catalog (when published)

```bash
hermes plugins install tach
hermes plugins enable tach
```

### Option 3: Editable / Package Install (Development)

```bash
pip install -e .
```

## Configuration

`tach` declares its full `config_schema` in `plugin.yaml`, so settings appear automatically in Hermes Desktop (*Settings -> Plugins*) and can be configured under `plugins.entries.tach.settings` in `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - tach
  entries:
    tach:
      settings:
        enabled: true
        show_footer: true
        footer_prefix: "\n\n---\n"
        include_model_in_footer: false
        include_token_breakdown: false
        estimate_tokens_fallback: false
        jsonl_log_enabled: true
        jsonl_log_path: ""          # defaults to ~/.hermes/plugin-data/tach/metrics.jsonl
        log_queue_maxsize: 1024
```

### Configuration Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | Master toggle for collecting and reporting metrics. |
| `show_footer` | `bool` | `true` | Append compact metrics summary to each assistant response. |
| `footer_prefix` | `str` | `"\n\n---\n"` | Separator inserted before the footer line. |
| `include_model_in_footer` | `bool` | `false` | Prefix footer with `provider/model` (or `model`). |
| `include_token_breakdown` | `bool` | `false` | Show `prompt in / completion out (total tok)` instead of compact output tokens. |
| `estimate_tokens_fallback` | `bool` | `false` | Estimate completion tokens (`~4 chars/tok`, prefixed with `~`) if a provider omits usage. |
| `jsonl_log_enabled` | `bool` | `false` | Enable append-only JSONL logging for comparing models/endpoints over time. |
| `jsonl_log_path` | `str` | `""` | Custom JSONL path (supports `~` and env vars). Blank uses `<HERMES_HOME>/plugin-data/tach/metrics.jsonl`. |
| `log_queue_maxsize` | `int` | `1024` | Bounded queue capacity for the background JSONL writer. |

### Environment Variable Overrides

Any setting can also be overridden with `HERMES_TACH_<KEY>` (e.g. `HERMES_TACH_SHOW_FOOTER=false`, `HERMES_TACH_JSONL_LOG_ENABLED=true`, `HERMES_TACH_JSONL_LOG_PATH=/tmp/bench.jsonl`).

## Graceful Fallbacks

- **Non-streaming calls (or older Hermes versions without `on_stream_*` hooks):** `tach` falls back seamlessly to `pre_llm_call` -> `post_llm_call`, reporting total latency and end-to-end `tok/s` while omitting TTFT (e.g. `42.8 tok/s | 312 tok | 7.3s`).
- **Missing token counts:** If a provider omits usage data, `tach` reports `tok n/a` without crashing (e.g. `TTFT 180ms | tok n/a | 7.3s`), or estimates completion tokens (`~312 tok`, `~42.8 tok/s`) when `estimate_tokens_fallback: true`.

## JSONL Metrics Schema

Each line written to `metrics.jsonl` is a self-contained JSON object:

```json
{
  "timestamp": "2026-12-16T20:15:04.123456Z",
  "plugin_version": "0.1.0",
  "session_id": "sess-1",
  "turn_id": "turn-3",
  "model": "claude-sonnet-4",
  "provider": "anthropic",
  "endpoint": "https://api.anthropic.com",
  "streaming": true,
  "ttft_ms": 180.0,
  "generation_ms": 7289.72,
  "total_latency_ms": 7469.72,
  "tokens_per_second": 42.8,
  "prompt_tokens": 1240,
  "completion_tokens": 312,
  "total_tokens": 1552,
  "tokens_estimated": false,
  "chunk_count": 87,
  "output_chars": 1248
}
```

## Updating `tach` Safely

Because configuration (`~/.hermes/config.yaml`) and logs (`~/.hermes/plugin-data/tach/`) live outside the plugin directory and new config keys always have safe defaults, upgrading never overwrites your settings or historical metrics:

- **Native Hermes CLI (catalog installs):**
  ```bash
  hermes plugins update tach
  ```
- **Git-based installs (Linux / macOS):**
  ```bash
  ~/.hermes/plugins/tach/scripts/update.sh
  # or manually:
  git -C ~/.hermes/plugins/tach pull --ff-only
  ```
- **Git-based installs (Windows PowerShell):**
  ```powershell
  & "$HOME\.hermes\plugins\tach\scripts\update.ps1"
  ```
- **Package installs:**
  ```bash
  pip install --upgrade hermes-plugin-tach
  ```

## Development & Testing

```bash
pytest
```
