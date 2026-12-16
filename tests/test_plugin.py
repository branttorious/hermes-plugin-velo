"""End-to-end lifecycle tests for TachPlugin and Hermes directory-plugin loading."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from tach.config import TachConfig
from tach.plugin import CORE_HOOKS, STREAM_HOOKS, TachPlugin, register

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

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    def register_hook(self, name: str, callback: Callable[..., Any]) -> None:
        if self.supported_hooks is not None and name not in self.supported_hooks:
            raise ValueError(f"Unsupported hook: {name}")
        self.hooks[name] = callback


def test_full_streaming_turn_lifecycle_and_jsonl_output(tmp_path: Path) -> None:
    clock = FakeClock(initial=10.0)
    data_dir = tmp_path / "plugin-data" / "tach"
    ctx = FakePluginContext(
        config={
            "show_footer": True,
            "jsonl_log_enabled": True,
        },
        data_dir=data_dir,
    )

    plugin = register(ctx, clock=clock, env={})
    assert plugin.streaming_hooks_supported is True
    assert set(plugin.registered_hooks) == set(CORE_HOOKS) | set(STREAM_HOOKS)

    try:
        # 1. pre_llm_call at t=10.000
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

        # 2. stream starts at t=10.050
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

        # 3. post_llm_call with usage slightly later (post-processing overhead excluded from stream end)
        clock.advance(0.03)
        ctx.hooks["post_llm_call"](
            session_id="sess-1",
            turn_id="turn-1",
            usage={"prompt_tokens": 120, "completion_tokens": 312, "total_tokens": 432},
        )

        # 4. transform_llm_output appends compact footer once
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


def test_older_hermes_host_without_stream_hooks_falls_back_cleanly(tmp_path: Path) -> None:
    clock = FakeClock(initial=5.0)
    ctx = FakePluginContext(
        config={"show_footer": True},
        data_dir=tmp_path / "data",
        supported_hooks=set(CORE_HOOKS),  # No on_stream_* hooks in host VALID_HOOKS
    )

    plugin = register(ctx, clock=clock, env={})
    assert plugin.streaming_hooks_supported is False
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


def test_reverse_hook_order_transform_before_post_llm_call(tmp_path: Path) -> None:
    clock = FakeClock(initial=1.0)
    data_dir = tmp_path / "data"
    ctx = FakePluginContext(
        config={"show_footer": True, "jsonl_log_enabled": True},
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

        # transform_llm_output runs BEFORE post_llm_call
        transformed = ctx.hooks["transform_llm_output"](response_text="Hi", session_id="s2")
        assert transformed == "Hi\n\n---\n40.0 tok/s | TTFT 250ms | 30 tok | 1.0s"

        # post_llm_call then fires and writes exactly one JSONL record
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
        config=TachConfig(enabled=True, show_footer=False),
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
        config=TachConfig(enabled=False, show_footer=True),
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
        config=TachConfig(enabled=True, show_footer=True),
        data_dir=tmp_path,
        clock=clock,
    )

    plugin.on_pre_llm_call(session_id="A", model="model-A")
    clock.advance(1.0)
    plugin.on_pre_llm_call(session_id="B", model="model-B")
    clock.advance(1.0)
    # Session B finishes after 1.0s
    plugin.on_post_llm_call(session_id="B", usage={"completion_tokens": 100})
    clock.advance(2.0)
    # Session A finishes after 4.0s
    plugin.on_post_llm_call(session_id="A", usage={"completion_tokens": 200})

    out_b = plugin.on_transform_llm_output("Resp B", session_id="B")
    out_a = plugin.on_transform_llm_output("Resp A", session_id="A")

    assert out_b == "Resp B\n\n---\n100.0 tok/s | 100 tok | 1.0s"
    assert out_a == "Resp A\n\n---\n50.0 tok/s | 200 tok | 4.0s"


def test_root_directory_plugin_entrypoint_loads_like_hermes(tmp_path: Path) -> None:
    # Simulates Hermes PluginManager loading ~/.hermes/plugins/tach/__init__.py dynamically
    spec = importlib.util.spec_from_file_location(
        "hermes_loaded_tach_plugin",
        REPO_ROOT / "__init__.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ctx = FakePluginContext(data_dir=tmp_path / "data")
    plugin = module.register(ctx, env={})
    assert isinstance(plugin, TachPlugin)
    assert "pre_llm_call" in ctx.hooks
    assert "post_llm_call" in ctx.hooks
    assert "transform_llm_output" in ctx.hooks
