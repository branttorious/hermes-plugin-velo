# Changelog

All notable changes to `velo` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-17

### Fixed
- **Zombie turns / runaway `gen` & `turn` timers:** Added per-turn inactivity TTL eviction, froze `t_stream_end` when `transform_llm_output` fires before `post_llm_call`, prevented anonymous fallback from hijacking completed turns, and started fresh `TurnState`s when `on_stream_start` fires after a turn has already emitted its footer (fixes stuck tool counts and multi-hour/multi-day `gen` timers on DirectSDK/persistent backends).
- **Duplicate / stacked footers on long outputs:** Made `on_transform_llm_output` idempotent via trailing-footer detection and per-`(session_id, turn_id)` deduplication.
- **Buffered burst-flush spikes (`20,000+ tok/s` over `30–50ms`):** Captured bounded streamed delta text for accurate per-stream BPE estimation and added burst-flush detection that falls back to realistic end-to-end call throughput when a backend buffers and flushes a large response all at once.
- **Long duration readability:** Formatted durations ≥60s as `Xm Ys` and ≥1h as `Xh Ym` (e.g. `5m 15s`, `1h 2m`).

## [0.3.0] - 2026-12-17

### Changed
- Renamed plugin, Python package, manifest, slash command (`/velo`), data directory (`<HERMES_HOME>/plugin-data/velo/`), and env prefix (`HERMES_VELO_*`) from `tach` to `velo` to match `hermes-plugin-velo`.
- Retained backwards-compatible fallback reading for legacy `plugins.entries.tach.settings` and `HERMES_TACH_*` env vars so existing configurations migrate smoothly.

## [0.2.1] - 2026-12-17

### Fixed
- Removed `pyproject.toml` (moving pytest config to `pytest.ini`) so `hermes pm` / `uv lock` does not treat the plugin as a buildable workspace member and collide when enabled across multiple Hermes agents/profiles.

## [0.2.0] - 2026-12-16

### Added
- Styled `rich` footer preset (default) featuring speed-tier icons (`⚡` / `🚀` / `🟢` / `🟡` / `🐢`), bold monospace `tok/s`, inline code metric pills, and active model badge — alongside `compact` and `minimal` presets.
- Tool-aware TTFT & multi-step turn tracking via `pre_tool_call` and `post_tool_call` hooks so tool execution time is tracked separately (`gen`, `tools`, `turn`) and never inflates TTFT.
- Slash command for session & all-time model leaderboards (`last`, `history`, `reset`).
- BPE-aware zero-dependency token estimator plus `chars_per_second` telemetry.

### Changed
- Enabled `estimate_tokens_fallback`, `jsonl_log_enabled`, and `include_model_in_footer` by default for out-of-the-box local model benchmarking.

## [0.1.0] - 2026-12-16

### Added
- Initial release with per-turn streaming/non-streaming timing, token extraction, compact response footer, non-blocking JSONL logging, upgrade-safe config defaults, and safe git update scripts.
