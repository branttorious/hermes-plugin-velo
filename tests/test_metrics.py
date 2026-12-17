"""Unit tests for timing math, token extraction, BPE estimation, footers, and /velo reports."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from velo.metrics import (
    TokenUsage,
    TurnState,
    compute_turn_metrics,
    estimate_token_count,
    extract_model_info,
    extract_token_usage,
    format_last_report,
    format_summary_report,
    has_velo_footer,
)


def test_streaming_metrics_exclude_ttft_from_throughput() -> None:
    state = TurnState(
        t_start=10.0,
        t_first_token=10.18,
        t_stream_end=17.47,
        streaming=True,
        chunk_count=40,
        output_chars=1248,
        model="claude-sonnet-4",
        provider="anthropic",
        endpoint="https://api.anthropic.com",
    )
    usage = TokenUsage(prompt_tokens=100, completion_tokens=312, total_tokens=412)

    metrics = compute_turn_metrics(state, t_end=17.50, usage=usage)

    assert metrics.streaming is True
    assert metrics.ttft_ms == pytest.approx(180.0, rel=1e-6)
    assert metrics.generation_ms == pytest.approx(7290.0, rel=1e-6)
    assert metrics.total_latency_ms == pytest.approx(7470.0, rel=1e-6)
    assert metrics.tokens_per_second == pytest.approx(312 / 7.29, rel=1e-6)
    assert metrics.chars_per_second == pytest.approx(1248 / 7.29, rel=1e-6)
    assert metrics.format_footer(style="compact") == "42.8 tok/s | TTFT 180ms | 312 tok | 7.5s"
    assert (
        metrics.format_footer(style="rich", include_model=True)
        == "> 🚀 **`42.8 tok/s`** · `TTFT 180ms` · `312 tok` · `7.5s` · *`anthropic/claude-sonnet-4`*"
    )
    assert metrics.format_footer(style="minimal") == "🚀 42.8 tok/s · 180ms · 312 tok"


def test_rich_footer_omits_generic_custom_provider_prefix() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.15,
        t_stream_end=1.15,
        streaming=True,
        output_chars=320,
        model="deepseek-flash",
        provider="custom",
    )
    metrics = compute_turn_metrics(
        state,
        t_end=1.15,
        usage=TokenUsage(completion_tokens=80),
    )
    assert (
        metrics.format_footer(style="rich", include_model=True)
        == "> ⚡ **`80.0 tok/s`** · `TTFT 150ms` · `80 tok` · `1.1s` · *`deepseek-flash`*"
    )


def test_streaming_single_chunk_avoids_zero_division() -> None:
    state = TurnState(
        t_start=1.0,
        t_first_token=1.5,
        t_stream_end=1.5,
        streaming=True,
        chunk_count=1,
        output_chars=20,
    )
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    metrics = compute_turn_metrics(state, t_end=1.5, usage=usage)

    assert metrics.ttft_ms == pytest.approx(500.0)
    assert metrics.generation_ms == pytest.approx(0.0)
    assert metrics.tokens_per_second == pytest.approx(10.0)
    assert metrics.format_footer(style="compact") == "10.0 tok/s | TTFT 500ms | 5 tok | 500ms"


def test_non_streaming_fallback_omits_ttft() -> None:
    state = TurnState(
        t_start=20.0,
        streaming=False,
        model="gpt-4.1",
        provider="openai",
    )
    usage = TokenUsage(prompt_tokens=200, completion_tokens=150, total_tokens=350)

    metrics = compute_turn_metrics(state, t_end=23.0, usage=usage)

    assert metrics.streaming is False
    assert metrics.ttft_ms is None
    assert metrics.total_latency_ms == pytest.approx(3000.0)
    assert metrics.generation_ms == pytest.approx(3000.0)
    assert metrics.tokens_per_second == pytest.approx(50.0)
    assert metrics.format_footer(style="compact") == "50.0 tok/s | 150 tok | 3.0s"


def test_missing_token_counts_when_estimation_disabled() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.2,
        t_stream_end=2.2,
        streaming=True,
        chunk_count=12,
        output_chars=400,
    )

    metrics = compute_turn_metrics(
        state,
        t_end=2.2,
        usage=TokenUsage(),
        estimate_tokens_fallback=False,
    )

    assert metrics.prompt_tokens is None
    assert metrics.completion_tokens is None
    assert metrics.total_tokens is None
    assert metrics.tokens_per_second is None
    assert metrics.tokens_estimated is False
    assert metrics.format_footer(style="compact") == "TTFT 200ms | tok n/a | 2.2s"


def test_missing_token_counts_default_auto_estimation_computes_tps() -> None:
    sample_text = "This is a local Spark model response without provider usage metadata." * 5
    state = TurnState(
        t_start=0.0,
        t_first_token=0.2,
        t_stream_end=2.2,
        streaming=True,
        chunk_count=12,
        output_chars=len(sample_text),
        model="deepseek-flash",
        provider="custom",
    )

    metrics = compute_turn_metrics(
        state,
        t_end=2.2,
        usage=TokenUsage(),
        estimate_tokens_fallback=True,
        fallback_text=sample_text,
    )

    assert metrics.tokens_estimated is True
    assert metrics.completion_tokens is not None and metrics.completion_tokens > 40
    assert metrics.tokens_per_second == pytest.approx(metrics.completion_tokens / 2.0)
    rich = metrics.format_footer(style="rich", include_model=True)
    assert "~" in rich and "tok/s" in rich and "deepseek-flash" in rich


def test_estimate_token_count_handles_text_and_char_fallback() -> None:
    assert estimate_token_count("Hello world, this is a test!") >= 6
    assert estimate_token_count("", char_count=400) == 100
    assert estimate_token_count("", char_count=0) == 0


def test_footer_with_model_and_token_breakdown() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.1,
        t_stream_end=1.1,
        streaming=True,
        model="llama-3.3-70b",
        provider="vllm",
    )
    usage = TokenUsage(prompt_tokens=500, completion_tokens=100, total_tokens=600)

    metrics = compute_turn_metrics(state, t_end=1.1, usage=usage)
    footer = metrics.format_footer(
        style="compact",
        include_model=True,
        include_token_breakdown=True,
    )

    assert footer == "vllm/llama-3.3-70b | 100.0 tok/s | TTFT 100ms | 500 in / 100 out (600 tok) | 1.1s"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75}},
            (50, 25, 75),
        ),
        (
            {"usage": {"input_tokens": 120, "output_tokens": 80}},
            (120, 80, 200),
        ),
        (
            {
                "response": SimpleNamespace(
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=30,
                        candidates_token_count=45,
                        total_token_count=75,
                    )
                )
            },
            (30, 45, 75),
        ),
        (
            {"usage": {"prompt_tokens": 40, "total_tokens": 100}},
            (40, 60, 100),
        ),
        (
            {"usage": {"prompt_tokens": -5, "completion_tokens": "bad", "total_tokens": True}},
            (None, None, None),
        ),
    ],
)
def test_extract_token_usage_provider_variants(
    payload: dict, expected: tuple[int | None, int | None, int | None]
) -> None:
    usage = extract_token_usage(payload)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == expected


def test_extract_model_info_from_kwargs_and_response() -> None:
    payload = {
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "response": SimpleNamespace(model="nousresearch/hermes-3-llama-3.1-70b"),
    }
    model, provider, endpoint = extract_model_info(payload)
    assert model == "nousresearch/hermes-3-llama-3.1-70b"
    assert provider == "openrouter"
    assert endpoint == "https://openrouter.ai/api/v1"


def test_summary_and_last_reports_render_markdown() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.2,
        t_stream_end=2.2,
        streaming=True,
        output_chars=400,
        model="deepseek-flash",
        provider="custom",
    )
    metrics = compute_turn_metrics(state, t_end=2.2, usage=TokenUsage(completion_tokens=120))
    last_md = format_last_report(metrics)
    assert "Velo — Last Turn" in last_md
    assert "deepseek-flash" in last_md
    assert "60.0 tok/s" in last_md
    assert "200ms" in last_md

    table_md = format_summary_report([metrics.to_dict()])
    assert "Velo — Model Performance Summary" in table_md
    assert "| `deepseek-flash` | 1 |" in table_md
    assert "60.0" in table_md


def test_buffered_burst_flush_falls_back_to_call_duration_instead_of_30k_tps() -> None:
    # Reproduces DirectSDK buffering ~1000 tokens for 8.2s then flushing in 40ms
    state = TurnState(
        t_start=0.0,
        t_first_token=8.20,
        t_stream_end=8.24,
        streaming=True,
        chunk_count=2,
        output_chars=4000,
        model="claude-opus-5-5",
        provider="claude-subscription-directsdk-experimental",
    )
    metrics = compute_turn_metrics(
        state,
        t_end=8.24,
        usage=TokenUsage(completion_tokens=1000),
    )

    assert metrics.buffered_stream is True
    assert metrics.ttft_ms is None  # Buffered wait is not true TTFT
    # Falls back to 1000 / 8.24s = ~121.4 tok/s instead of 25,000 tok/s
    assert metrics.tokens_per_second == pytest.approx(1000 / 8.24, rel=1e-4)
    assert metrics.tokens_per_second < 200.0


def test_long_durations_format_as_minutes_and_hours() -> None:
    state = TurnState(
        t_start=0.0,
        t_call_start=315.0,
        t_first_token=316.0,
        t_stream_end=392.6,
        streaming=True,
        tool_calls=20,
        tool_time_s=315.0,
        model="claude-opus-5-5",
    )
    metrics = compute_turn_metrics(
        state,
        t_end=392.6,
        usage=TokenUsage(completion_tokens=3000),
    )
    footer = metrics.format_footer(style="rich", include_model=True)
    assert "`gen 1m 17s`" in footer
    assert "`tools 5m 15s (20)`" in footer
    assert "`turn 6m 33s`" in footer


def test_has_velo_footer_detects_all_styles() -> None:
    assert has_velo_footer("Hello\n\n> ⚡ **`64.2 tok/s`** · `TTFT 180ms` · `312 tok` · `5.0s`")
    assert has_velo_footer("Hello\n\n42.8 tok/s | TTFT 180ms | 312 tok | 7.5s")
    assert has_velo_footer("Hello\n\n🚀 42.8 tok/s · 180ms · 312 tok")
    assert has_velo_footer("Hello\n\nTTFT 200ms | tok n/a | 2.2s")
    assert not has_velo_footer("Regular assistant reply with no footer.")
