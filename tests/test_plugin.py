"""End-to-end lifecycle tests for TachPlugin, tool-aware TTFT, /tach command, and Hermes loading."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from tach.config import TachConfig
from tach.plugin import CORE_HOOKS, STREAM_HOOKS, TOOL_HOOKS, TachPlugin, register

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
    data_dir = tmp_path / "plugin-data" / "tach"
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

        # Empty delta should NOT trigger TTFT
        clock.advance(0.05)
        ctx.hooks["on_stream_delta"](session_id="sess-1", turn_id="turn-1", delta="")

        # First real delta at t=10.180 -> TTFT = 180ms
        clock.advance(0.08)
        ctx.hooks["on_stream_delta"](session_id="sess-1", turn_id="turn-1", delta="Hello ")

        # Subsequent deltas until t=17.470 -> generation = 7.29s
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

        # Calling transform_llm_output again without a new turn returns None (no double footer)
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
    """Reproduces a local Spark model turn with tool calls & no provider usage metadata."""
    clock = FakeClock(initial=0.0)
    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = register(ctx, clock=clock, env={})

    try:
        ctx.hooks["pre_llm_call"](
            session_id="spark",
            model="deepseek-flash",
            provider="custom",
        )
        # Initial planning takes 0.5s, then 2 tool calls run for 40.4s total
        clock.advance(0.5)
        ctx.hooks["pre_tool_call"](session_id="spark", tool_name="terminal")
        clock.advance(20.0)
        ctx.hooks["post_tool_call"](session_id="spark", tool_name="terminal")

        clock.advance(0.2)
        ctx.hooks["pre_tool_call"](session_id="spark", tool_name="read_file")
        clock.advance(20.4)
        ctx.hooks["post_tool_call"](session_id="spark", tool_name="read_file")
        # Last tool finished at t = 41.1s

        # Final LLM call TTFT is 0.42s (at t = 41.52s)
        clock.advance(0.42)
        ctx.hooks["on_stream_start"](session_id="spark")
        body = "Checked everything end to end on the hub and verified all 25 unit tests passed. " * 10
        ctx.hooks["on_stream_delta"](session_id="spark", delta=body[:40])

        # Stream generates for 5.68s -> ends at t = 47.2s
        clock.advance(5.68)
        ctx.hooks["on_stream_delta"](session_id="spark", delta=body[40:])
        ctx.hooks["on_stream_end"](session_id="spark")

        # Local provider omits usage completely; transform runs before post_llm_call
        out = ctx.hooks["transform_llm_output"](response_text=body, session_id="spark")
        ctx.hooks["post_llm_call"](session_id="spark", assistant_response=body)

        assert out is not None
        assert plugin.last_metrics is not None
        # TTFT must be 420ms (NOT 41,520ms!)
        assert plugin.last_metrics.ttft_ms == pytest.approx(420.0)
        assert plugin.last_metrics.generation_ms == pytest.approx(5680.0)
        assert plugin.last_metrics.total_latency_ms == pytest.approx(47200.0)
        assert plugin.last_metrics.tool_calls == 2
        assert plugin.last_metrics.tool_time_ms == pytest.approx(40400.0)
        # tok/s MUST register via auto token estimation
        assert plugin.last_metrics.tokens_estimated is True
        assert plugin.last_metrics.tokens_per_second is not None
        assert plugin.last_metrics.tokens_per_second > 15.0

        # Rich footer renders cleanly with speed badge, TTFT, gen, tools, turn, and model
        assert "`TTFT 420ms`" in out
        assert "tok/s" in out
        assert "`gen 5.7s`" in out
        assert "`tools 40.4s (2)`" in out
        assert "`turn 47.2s`" in out
        assert "*`deepseek-flash`*" in out
    finally:
        plugin.close(timeout=2.0)


def test_tach_slash_command_summary_last_history_and_reset(tmp_path: Path) -> None:
    clock = FakeClock(initial=0.0)
    data_dir = tmp_path / "data"
    ctx = FakePluginContext(data_dir=data_dir)
    plugin = register(ctx, clock=clock, env={})

    try:
        assert "tach" in ctx.commands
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

        summary = ctx.commands["tach"]("")
        assert "Tach — Session Performance" in summary
        assert "`deepseek-flash`" in summary
        assert "80.0" in summary

        last = ctx.commands["tach"]("last")
        assert "Tach — Last Turn" in last
        assert "80.0 tok/s" in last

        reset_msg = ctx.commands["tach"]("reset")
        assert "Cleared" in reset_msg
        assert plugin.last_metrics is None

        # Historical JSONL still intact after session reset
        history = ctx.commands["tach"]("history")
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
    plugin_no_footer = TachPlugin(
        config=TachConfig(enabled=True, show_footer=False, jsonl_log_enabled=False),
        data_dir=tmp_path,
        clock=clock,
    )
    plugin_no_footer.on_pre_llm_call(session_id="s1", model="m1")
    clock.advance(1.0)
    plugin_no_footer.on_post_llm_call(session_id="s1", usage={"completion_tokens": 50})
    assert plugin_no_footer.on_transform_llm_output("Answer", session_id="s1") is None
    assert plugin_no_footer.last_metrics is not None
    assert plugin_no_footer.last_metrics.tokens_per_second == pytest.approx(50.0)

    plugin_disabled = TachPlugin(
        config=TachConfig(enabled=False, show_footer=True, jsonl_log_enabled=False),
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
    plugin = TachPlugin(
        config=TachConfig(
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
        "hermes_loaded_tach_plugin",
        REPO_ROOT / "__init__.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = module.register(ctx, env={})
    try:
        assert isinstance(plugin, TachPlugin)
        assert "pre_llm_call" in ctx.hooks
        assert "post_llm_call" in ctx.hooks
        assert "transform_llm_output" in ctx.hooks
        assert "tach" in ctx.commands
    finally:
        plugin.close(timeout=2.0)
