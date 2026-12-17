"""End-to-end lifecycle tests for VeloPlugin, tool-aware TTFT, /velo command, and Hermes loading."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from velo.config import VeloConfig
from velo.plugin import CORE_HOOKS, STREAM_HOOKS, TOOL_HOOKS, VeloPlugin, register

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


class FakePluginContext:
    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        data_dir: Path | None = None,
        supported_hooks: set[str] | None = None,
    ) -> None:
        self._config = config or {}
        self.data_dir = str(data_dir) if data_dir is not None else None
        self.supported_hooks = supported_hooks
        self.hooks: dict[str, Callable[..., Any]] = {}
        self.commands: dict[str, Callable[..., Any]] = {}

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    def register_hook(self, name: str, callback: Callable[..., Any]) -> None:
        if self.supported_hooks is not None and name not in self.supported_hooks:
            raise ValueError(f"Unsupported hook: {name}")
        self.hooks[name] = callback

    def register_command(
        self,
        *,
        name: str,
        handler: Callable[..., Any],
        description: str = "",
        args_hint: str = "",
    ) -> None:
        self.commands[name] = handler


def test_full_streaming_turn_lifecycle_and_jsonl_output(tmp_path: Path) -> None:
    clock = FakeClock(initial=10.0)
    data_dir = tmp_path / "plugin-data" / "velo"
    ctx = FakePluginContext(
        config={
            "show_footer": True,
            "footer_style": "compact",
            "footer_prefix": "\n\n---\n",
            "include_model_in_footer": False,
            "jsonl_log_enabled": True,
        },
        data_dir=data_dir,
    )

    plugin = register(ctx, clock=clock, env={})
    assert plugin.streaming_hooks_supported is True
    assert plugin.tool_hooks_supported is True
    assert plugin.command_registered is True
    assert set(plugin.registered_hooks) == set(CORE_HOOKS) | set(TOOL_HOOKS) | set(STREAM_HOOKS)

    try:
        assert (
            ctx.hooks["pre_llm_call"](
                session_id="sess-1",
                turn_id="turn-1",
                model="claude-sonnet-4",
                provider="anthropic",
                endpoint="https://api.anthropic.com",
            )
            is None
        )

        clock.advance(0.05)
        ctx.hooks["on_stream_start"](session_id="sess-1", turn_id="turn-1")

        clock.advance(0.05)
        ctx.hooks["on_stream_delta"](session_id="sess-1", turn_id="turn-1", delta="")

        clock.advance(0.08)
        ctx.hooks["on_stream_delta"](session_id="sess-1", turn_id="turn-1", delta="Hello ")

        clock.advance(7.29)
        ctx.hooks["on_stream_delta"](session_id="sess-1", turn_id="turn-1", delta="world!")
        ctx.hooks["on_stream_end"](session_id="sess-1", turn_id="turn-1")

        clock.advance(0.03)
        ctx.hooks["post_llm_call"](
            session_id="sess-1",
            turn_id="turn-1",
            usage={"prompt_tokens": 120, "completion_tokens": 312, "total_tokens": 432},
        )

        transformed = ctx.hooks["transform_llm_output"](
            response_text="Hello world!",
            session_id="sess-1",
        )
        assert transformed == "Hello world!\n\n---\n42.8 tok/s | TTFT 180ms | 312 tok | 7.5s"

        assert (
            ctx.hooks["transform_llm_output"](
                response_text="Second call",
                session_id="sess-1",
            )
            is None
        )

        assert plugin.flush(timeout=2.0) is True
    finally:
        plugin.close(timeout=2.0)

    log_file = data_dir / "metrics.jsonl"
    assert log_file.is_file()
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    rec = records[0]
    assert rec["model"] == "claude-sonnet-4"
    assert rec["provider"] == "anthropic"
    assert rec["endpoint"] == "https://api.anthropic.com"
    assert rec["streaming"] is True
    assert rec["ttft_ms"] == pytest.approx(180.0)
    assert rec["generation_ms"] == pytest.approx(7290.0)
    assert rec["total_latency_ms"] == pytest.approx(7470.0)
    assert rec["tokens_per_second"] == pytest.approx(42.8, abs=0.05)
    assert rec["prompt_tokens"] == 120
    assert rec["completion_tokens"] == 312
    assert rec["total_tokens"] == 432
    assert rec["chunk_count"] == 2
    assert rec["output_chars"] == len("Hello world!")


def test_multi_step_tool_turn_separates_tool_time_from_final_ttft_and_estimates_local_tokens(
    tmp_path: Path,
) -> None:
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](
            session_id="spark",
            model="deepseek-flash",
            provider="custom",
        )
        clock.advance(0.5)
        ctx.hooks["pre_tool_call"](session_id="spark", tool_name="terminal")
        clock.advance(20.0)
        ctx.hooks["post_tool_call"](session_id="spark", tool_name="terminal")

        clock.advance(0.2)
        ctx.hooks["pre_tool_call"](session_id="spark", tool_name="read_file")
        clock.advance(20.4)
        ctx.hooks["post_tool_call"](session_id="spark", tool_name="read_file")

        clock.advance(0.42)
        ctx.hooks["on_stream_start"](session_id="spark")
        body = "Checked everything end to end on the hub and verified all unit tests passed. " * 10
        ctx.hooks["on_stream_delta"](session_id="spark", delta=body[:40])

        clock.advance(5.68)
        ctx.hooks["on_stream_delta"](session_id="spark", delta=body[40:])
        ctx.hooks["on_stream_end"](session_id="spark")

        out = ctx.hooks["transform_llm_output"](response_text=body, session_id="spark")
        ctx.hooks["post_llm_call"](session_id="spark", assistant_response=body)

        assert out is not None
        assert plugin.last_metrics is not None
        assert plugin.last_metrics.ttft_ms == pytest.approx(420.0)
        assert plugin.last_metrics.generation_ms == pytest.approx(5680.0)
        assert plugin.last_metrics.total_latency_ms == pytest.approx(47200.0)
        assert plugin.last_metrics.tool_calls == 2
        assert plugin.last_metrics.tool_time_ms == pytest.approx(40400.0)
        assert plugin.last_metrics.tokens_estimated is True
        assert plugin.last_metrics.tokens_per_second is not None
        assert plugin.last_metrics.tokens_per_second > 15.0

        assert "`TTFT 420ms`" in out
        assert "tok/s" in out
        assert "`gen 5.7s`" in out
        assert "`tools 40.4s (2)`" in out
        assert "`turn 47.2s`" in out
        assert "*`deepseek-flash`*" in out
    finally:
        plugin.close(timeout=2.0)


def test_velo_slash_command_summary_last_history_and_reset(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    data_dir = tmp_path / "data"
    ctx = FakePluginContext(data_dir=data_dir)
    plugin = register(ctx, clock=clock, env={})

    try:
        assert "velo" in ctx.commands
        ctx.hooks["pre_llm_call"](session_id="s1", model="deepseek-flash", provider="custom")
        clock.advance(0.2)
        ctx.hooks["on_stream_start"](session_id="s1")
        ctx.hooks["on_stream_delta"](session_id="s1", delta="hello")
        clock.advance(1.0)
        ctx.hooks["on_stream_end"](session_id="s1")
        ctx.hooks["post_llm_call"](
            session_id="s1",
            usage={"prompt_tokens": 50, "completion_tokens": 80, "total_tokens": 130},
        )
        assert plugin.flush(timeout=2.0) is True

        summary = ctx.commands["velo"]("")
        assert "Velo — Session Performance" in summary
        assert "`deepseek-flash`" in summary
        assert "80.0" in summary

        last = ctx.commands["velo"]("last")
        assert "Velo — Last Turn" in last
        assert "80.0 tok/s" in last

        reset_msg = ctx.commands["velo"]("reset")
        assert "Cleared" in reset_msg
        assert plugin.last_metrics is None

        history = ctx.commands["velo"]("history")
        assert "All-Time Model Leaderboard" in history
        assert "`deepseek-flash`" in history
    finally:
        plugin.close(timeout=2.0)


def test_older_hermes_host_without_stream_or_tool_hooks_falls_back_cleanly(tmp_path: Path) -> None:
    clock = FakeClock(initial=5.0)
    ctx = FakePluginContext(
        config={
            "show_footer": True,
            "footer_style": "compact",
            "footer_prefix": "\n\n---\n",
            "include_model_in_footer": False,
        },
        data_dir=tmp_path / "data",
        supported_hooks=set(CORE_HOOKS),
    )

    plugin = register(ctx, clock=clock, env={})
    try:
        assert plugin.streaming_hooks_supported is False
        assert plugin.tool_hooks_supported is False
        assert plugin.registered_hooks == list(CORE_HOOKS)

        ctx.hooks["pre_llm_call"](session_id="s1", model="gpt-4o-mini", provider="openai")
        clock.advance(2.0)
        ctx.hooks["post_llm_call"](
            session_id="s1",
            usage={"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
        )

        out = ctx.hooks["transform_llm_output"](response_text="Done.", session_id="s1")
        assert out == "Done.\n\n---\n50.0 tok/s | 100 tok | 2.0s"
        assert plugin.last_metrics is not None
        assert plugin.last_metrics.ttft_ms is None
        assert plugin.last_metrics.streaming is False
    finally:
        plugin.close(timeout=2.0)


def test_reverse_hook_order_transform_before_post_llm_call(tmp_path: Path) -> None:
    clock = FakeClock(initial=1.0)
    data_dir = tmp_path / "data"
    ctx = FakePluginContext(
        config={
            "show_footer": True,
            "footer_style": "compact",
            "footer_prefix": "\n\n---\n",
            "include_model_in_footer": False,
            "jsonl_log_enabled": True,
        },
        data_dir=data_dir,
    )
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](session_id="s2", model="local-llama", provider="ollama")
        clock.advance(0.25)
        ctx.hooks["on_stream_start"](session_id="s2")
        ctx.hooks["on_stream_delta"](session_id="s2", delta="Hi")
        clock.advance(0.75)
        ctx.hooks["on_stream_end"](
            session_id="s2",
            usage={"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        )

        transformed = ctx.hooks["transform_llm_output"](response_text="Hi", session_id="s2")
        assert transformed == "Hi\n\n---\n40.0 tok/s | TTFT 250ms | 30 tok | 1.0s"

        ctx.hooks["post_llm_call"](
            session_id="s2",
            usage={"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        )
        assert plugin.flush(timeout=2.0) is True
    finally:
        plugin.close(timeout=2.0)

    lines = (data_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_footer_toggle_and_master_disable(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    plugin_no_footer = VeloPlugin(
        config=VeloConfig(enabled=True, show_footer=False, jsonl_log_enabled=False),
        data_dir=tmp_path,
        clock=clock,
    )
    plugin_no_footer.on_pre_llm_call(session_id="s1", model="m1")
    clock.advance(1.0)
    plugin_no_footer.on_post_llm_call(session_id="s1", usage={"completion_tokens": 50})
    assert plugin_no_footer.on_transform_llm_output("Answer", session_id="s1") is None
    assert plugin_no_footer.last_metrics is not None
    assert plugin_no_footer.last_metrics.tokens_per_second == pytest.approx(50.0)

    plugin_disabled = VeloPlugin(
        config=VeloConfig(enabled=False, show_footer=True, jsonl_log_enabled=False),
        data_dir=tmp_path,
        clock=clock,
    )
    plugin_disabled.on_pre_llm_call(session_id="s1", model="m1")
    clock.advance(1.0)
    plugin_disabled.on_post_llm_call(session_id="s1", usage={"completion_tokens": 50})
    assert plugin_disabled.last_metrics is None
    assert plugin_disabled.on_transform_llm_output("Answer", session_id="s1") is None


def test_interleaved_sessions_remain_isolated(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    plugin = VeloPlugin(
        config=VeloConfig(
            enabled=True,
            show_footer=True,
            footer_style="compact",
            footer_prefix="\n\n---\n",
            include_model_in_footer=False,
            jsonl_log_enabled=False,
        ),
        data_dir=tmp_path,
        clock=clock,
    )

    plugin.on_pre_llm_call(session_id="A", model="model-A")
    clock.advance(1.0)
    plugin.on_pre_llm_call(session_id="B", model="model-B")
    clock.advance(1.0)
    plugin.on_post_llm_call(session_id="B", usage={"completion_tokens": 100})
    clock.advance(2.0)
    plugin.on_post_llm_call(session_id="A", usage={"completion_tokens": 200})

    out_b = plugin.on_transform_llm_output("Resp B", session_id="B")
    out_a = plugin.on_transform_llm_output("Resp A", session_id="A")

    assert out_b == "Resp B\n\n---\n100.0 tok/s | 100 tok | 1.0s"
    assert out_a == "Resp A\n\n---\n50.0 tok/s | 200 tok | 4.0s"


def test_root_directory_plugin_entrypoint_loads_like_hermes(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "hermes_loaded_velo_plugin",
        REPO_ROOT / "__init__.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = module.register(ctx, env={})
    try:
        assert isinstance(plugin, VeloPlugin)
        assert "pre_llm_call" in ctx.hooks
        assert "post_llm_call" in ctx.hooks
        assert "transform_llm_output" in ctx.hooks
        assert "velo" in ctx.commands
    finally:
        plugin.close(timeout=2.0)


def test_transform_is_idempotent_and_never_stacks_footers_on_long_outputs(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](session_id="s1", turn_id="t1", model="claude-opus-5-5")
        clock.advance(0.5)
        ctx.hooks["on_stream_start"](session_id="s1", turn_id="t1")
        ctx.hooks["on_stream_delta"](session_id="s1", turn_id="t1", delta="Long response " * 100)
        clock.advance(5.0)
        ctx.hooks["on_stream_end"](session_id="s1", turn_id="t1")
        ctx.hooks["post_llm_call"](
            session_id="s1",
            turn_id="t1",
            usage={"completion_tokens": 250},
        )

        first = ctx.hooks["transform_llm_output"](
            response_text="Long response " * 100,
            session_id="s1",
            turn_id="t1",
        )
        assert first is not None
        assert first.count("tok/s") == 1

        # Re-passing already-footered text must NOT append a second footer
        assert (
            ctx.hooks["transform_llm_output"](
                response_text=first,
                session_id="s1",
                turn_id="t1",
            )
            is None
        )
        # Even if a second post_llm_call fires for the same turn_id, turn stays deduplicated
        ctx.hooks["post_llm_call"](
            session_id="s1",
            turn_id="t1",
            usage={"completion_tokens": 250},
        )
        assert (
            ctx.hooks["transform_llm_output"](
                response_text="Second chunk of same turn",
                session_id="s1",
                turn_id="t1",
            )
            is None
        )
    finally:
        plugin.close(timeout=2.0)


def test_zombie_turn_never_carries_over_tools_or_grows_for_days(tmp_path: Path) -> None:
    """Reproduces the 25-tool / 449,724s zombie state bug when an SDK omits post_llm_call/pre_llm_call."""
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        # Turn 1: runs tools and emits footer via transform_llm_output, post_llm_call never fires
        ctx.hooks["pre_llm_call"](session_id="sdk", model="claude-opus-5-5")
        ctx.hooks["pre_tool_call"](session_id="sdk")
        clock.advance(60.0)
        ctx.hooks["post_tool_call"](session_id="sdk")
        clock.advance(1.0)
        ctx.hooks["on_stream_start"](session_id="sdk")
        ctx.hooks["on_stream_delta"](session_id="sdk", delta="Turn 1 reply.")
        clock.advance(2.0)
        out1 = ctx.hooks["transform_llm_output"](response_text="Turn 1 reply.", session_id="sdk")
        assert out1 is not None
        assert "`tools 1m (1)`" in out1

        # 5 days pass with no activity!
        clock.advance(5 * 86400)

        # Turn 2 begins directly via on_stream_start (SDK skipped pre_llm_call)
        ctx.hooks["on_stream_start"](session_id="sdk")
        clock.advance(0.3)
        ctx.hooks["on_stream_delta"](session_id="sdk", delta="Fresh turn 2 reply " * 20)
        clock.advance(2.0)
        ctx.hooks["on_stream_end"](session_id="sdk")
        out2 = ctx.hooks["transform_llm_output"](
            response_text="Fresh turn 2 reply " * 20,
            session_id="sdk",
        )
        assert out2 is not None
        assert plugin.last_metrics is not None
        # Must be a clean new turn: 0 tools, ~2.0s gen (NOT 5 days!)
        assert plugin.last_metrics.tool_calls == 0
        assert plugin.last_metrics.generation_ms == pytest.approx(2000.0)
        assert plugin.last_metrics.total_latency_ms == pytest.approx(2300.0)
        assert "tools" not in out2
    finally:
        plugin.close(timeout=2.0)


def test_abandoned_inflight_turn_evicted_after_idle_ttl(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](session_id="abandoned", model="claude-opus-5-5")
        clock.advance(1.0)
        ctx.hooks["on_stream_start"](session_id="abandoned")
        ctx.hooks["on_stream_delta"](session_id="abandoned", delta="partial...")

        # Abandoned for >10 minutes without any hook activity
        clock.advance(1200.0)

        # A stray transform_llm_output later must NOT emit a bogus 20-minute gen footer
        assert (
            ctx.hooks["transform_llm_output"](
                response_text="stray text",
                session_id="abandoned",
            )
            is None
        )
    finally:
        plugin.close(timeout=2.0)


def test_short_tail_stream_does_not_divide_full_concatenated_response_text(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](session_id="s1", model="claude-opus-5-5")
        clock.advance(1.0)
        ctx.hooks["on_stream_start"](session_id="s1")
        ctx.hooks["on_stream_delta"](session_id="s1", delta="Done.")
        clock.advance(0.04)  # 40ms tail stream for 5 chars
        ctx.hooks["on_stream_end"](session_id="s1")

        # Huge assembled multi-segment response passed to transform_llm_output
        huge_text = "Previously accumulated output text. " * 200
        out = ctx.hooks["transform_llm_output"](response_text=huge_text, session_id="s1")
        assert out is not None
        assert plugin.last_metrics is not None
        # Should estimate from the 5-char stream ("Done."), NOT from the 7,200-char huge_text!
        assert plugin.last_metrics.output_chars == len("Done.")
        assert plugin.last_metrics.tokens_per_second is not None
        assert plugin.last_metrics.tokens_per_second < 100.0
    finally:
        plugin.close(timeout=2.0)
