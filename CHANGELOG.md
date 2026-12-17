# Changelog

All notable changes to `velo` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
