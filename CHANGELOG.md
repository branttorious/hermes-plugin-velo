# Changelog

All notable changes to `tach` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

### Added
- Initial release of `tach`, a lightweight LLM performance metrics plugin for Hermes Agent.
- Per-turn timing via `pre_llm_call`, `on_stream_start`, `on_stream_delta`, `on_stream_end`, `post_llm_call`, and `transform_llm_output` hooks.
- Accurate streaming TTFT (ms), generation throughput (`tok/s` excluding TTFT), total latency (ms), token counts (prompt, completion, total), and model/provider/endpoint metadata.
- Graceful fallback for non-streaming calls, older Hermes runtimes without streaming observer hooks, and providers that omit token usage (including optional `~4 chars/tok` estimation).
- Toggleable compact response footer (e.g., `42.8 tok/s | TTFT 180ms | 312 tok | 7.3s`).
- Non-blocking background queue JSONL logger writing to `<HERMES_HOME>/plugin-data/tach/metrics.jsonl` (or a custom path) outside the plugin source directory.
- Upgrade-safe configuration merging with typed defaults, `config_schema` declarations in `plugin.yaml`, and `HERMES_TACH_*` environment overrides.
- Safe git-based update helper scripts (`scripts/update.sh` and `scripts/update.ps1`).
