"""Unit tests for timing math, token extraction, and compact formatting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tach.metrics import (
    TokenUsage,
    TurnState,
    compute_turn_metrics,
    extract_model_info,
    extract_token_usage,
)


def test_streaming_metrics_exclude_ttft_from_throughput() -> None:
    # Start at t=10.0, first token at 10.180 (TTFT=180ms), end at 17.470 (gen=7.29s, total=7.47s)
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
    # 312 / 7.29 = 42.79835... -> 42.8 tok/s (strictly excluding 180ms TTFT)
    assert metrics.tokens_per_second == pytest.approx(312 / 7.29, rel=1e-6)
    assert metrics.format_footer() == "42.8 tok/s | TTFT 180ms | 312 tok | 7.5s"


def test_streaming_single_chunk_avoids_zero_division() -> None:
    # Single chunk arrives right as stream finishes: t_first_token == t_stream_end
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
    # Falls back to total duration (5 / 0.5 = 10.0 tok/s) rather than ZeroDivisionError
    assert metrics.tokens_per_second == pytest.approx(10.0)
    assert metrics.format_footer() == "10.0 tok/s | TTFT 500ms | 5 tok | 500ms"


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
    assert metrics.format_footer() == "50.0 tok/s | 150 tok | 3.0s"


def test_missing_token_counts_default_fallback() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.2,
        t_stream_end=2.2,
        streaming=True,
        chunk_count=12,
        output_chars=400,
    )

    metrics = compute_turn_metrics(state, t_end=2.2, usage=TokenUsage())

    assert metrics.prompt_tokens is None
    assert metrics.completion_tokens is None
    assert metrics.total_tokens is None
    assert metrics.tokens_per_second is None
    assert metrics.tokens_estimated is False
    assert metrics.format_footer() == "TTFT 200ms | tok n/a | 2.2s"


def test_missing_token_counts_optional_estimation() -> None:
    state = TurnState(
        t_start=0.0,
        t_first_token=0.2,
        t_stream_end=2.2,
        streaming=True,
        chunk_count=12,
        output_chars=400,  # ~100 estimated completion tokens over 2.0s gen -> ~50.0 tok/s
    )

    metrics = compute_turn_metrics(
        state,
        t_end=2.2,
        usage=TokenUsage(),
        estimate_tokens_fallback=True,
    )

    assert metrics.completion_tokens == 100
    assert metrics.tokens_estimated is True
    assert metrics.tokens_per_second == pytest.approx(50.0)
    assert metrics.format_footer() == "~50.0 tok/s | TTFT 200ms | ~100 tok | 2.2s"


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
    footer = metrics.format_footer(include_model=True, include_token_breakdown=True)

    assert footer == "vllm/llama-3.3-70b | 100.0 tok/s | TTFT 100ms | 500 in / 100 out (600 tok) | 1.1s"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        # OpenAI dict
        (
            {"usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75}},
            (50, 25, 75),
        ),
        # Anthropic dict (auto-computes total)
        (
            {"usage": {"input_tokens": 120, "output_tokens": 80}},
            (120, 80, 200),
        ),
        # Gemini response object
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
        # Partial counts: derive completion from total - prompt
        (
            {"usage": {"prompt_tokens": 40, "total_tokens": 100}},
            (40, 60, 100),
        ),
        # Negative / malformed values ignored cleanly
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
