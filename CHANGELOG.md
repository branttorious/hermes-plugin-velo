# Changelog

All notable changes to `tach` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-17

### Fixed
- Removed `pyproject.toml` (moving pytest config to `pytest.ini`) so `hermes pm` / `uv lock` does not treat `tach` as a buildable workspace member and collide (`Two workspace members are both named hermes-plugin-tach`) when enabled across multiple Hermes agents/profiles.

## [0.2.0] - 2026-12-16

### Added
- Styled `rich` footer preset (new default) featuring speed-tier icons (`⚡` / `🚀` / `🟢` / `🟡` / `🐢`), bold monospace `tok/s`, inline code metric pills, and active model badge — alongside `compact` and `minimal` presets (`footer_style`, `show_speed_icon`).
- Tool-aware TTFT & multi-step turn tracking via `pre_tool_call` and `post_tool_call` hooks: tool execution time is now tracked separately (`gen`, `tools`, `turn`) so multi-step tool loops never inflate TTFT.
- `/tach` slash command (`ctx.register_command`) with `/tach` (session leaderboard), `/tach last` (detailed turn diagnostics), `/tach history` (all-time JSONL benchmark leaderboard), and `/tach reset`.
- BPE-aware zero-dependency token estimator (using `tiktoken` when installed, or a subword heuristic otherwise) plus `chars_per_second` telemetry.

### Changed
- Enabled `estimate_tokens_fallback` by default (`true`) so local OpenAI-compatible endpoints (e.g. DGX Spark / vLLM / llama.cpp) that omit streaming `usage` immediately report `~tok/s` and `~tok` while still preferring exact provider usage whenever available.
- Enabled `jsonl_log_enabled` (`true`) and `include_model_in_footer` (`true`) by default for out-of-the-box benchmarking across models.
- Omitted generic provider prefixes like `custom/` from model badges (displaying `deepseek-flash` cleanly while keeping specific prefixes like `anthropic/claude-sonnet-4`).

## [0.1.0] - 2026-12-16

### Added
- Initial release of `tach`, a lightweight LLM performance metrics plugin for Hermes Agent.
- Per-turn timing via `pre_llm_call`, `on_stream_start`, `on_stream_delta`, `on_stream_end`, `post_llm_call`, and `transform_llm_output` hooks.
- Streaming TTFT (ms), generation throughput (`tok/s` excluding TTFT), total latency (ms), token counts, and model/provider/endpoint metadata.
- Graceful fallback for non-streaming calls, older Hermes runtimes without streaming observer hooks, and providers that omit token usage.
- Non-blocking background queue JSONL logger writing to `<HERMES_HOME>/plugin-data/tach/metrics.jsonl`.
- Upgrade-safe configuration merging with typed defaults, `config_schema` declarations in `plugin.yaml`, and `HERMES_TACH_*` environment overrides.
- Safe git-based update helper scripts (`scripts/update.sh` and `scripts/update.ps1`).
