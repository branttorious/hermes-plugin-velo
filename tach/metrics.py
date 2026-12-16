"""Timing math, token usage extraction, and compact metric formatting for tach."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from .config import PLUGIN_VERSION

_CHARS_PER_ESTIMATED_TOKEN = 4.0


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage counts across LLM providers."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated: bool = False

    def is_empty(self) -> bool:
        return (
            self.prompt_tokens is None
            and self.completion_tokens is None
            and self.total_tokens is None
        )

    def merged_with(self, other: "TokenUsage") -> "TokenUsage":
        """Prefer non-None values from ``other`` over ``self``."""
        if other.is_empty():
            return self
        prompt = other.prompt_tokens if other.prompt_tokens is not None else self.prompt_tokens
        completion = (
            other.completion_tokens
            if other.completion_tokens is not None
            else self.completion_tokens
        )
        total = other.total_tokens if other.total_tokens is not None else self.total_tokens
        prompt, completion, total = _reconcile_token_counts(prompt, completion, total)
        estimated = other.estimated if other.completion_tokens is not None else self.estimated
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            estimated=estimated,
        )


def _as_non_negative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _read_field(obj: Any, *names: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _reconcile_token_counts(
    prompt: Optional[int],
    completion: Optional[int],
    total: Optional[int],
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    elif completion is None and total is not None and prompt is not None and total >= prompt:
        completion = total - prompt
    elif prompt is None and total is not None and completion is not None and total >= completion:
        prompt = total - completion
    return prompt, completion, total


def _extract_usage_from_obj(obj: Any) -> TokenUsage:
    if obj is None:
        return TokenUsage()
    prompt = _as_non_negative_int(
        _read_field(obj, "prompt_tokens", "input_tokens", "prompt_token_count")
    )
    completion = _as_non_negative_int(
        _read_field(
            obj,
            "completion_tokens",
            "output_tokens",
            "candidates_token_count",
            "generated_tokens",
        )
    )
    total = _as_non_negative_int(_read_field(obj, "total_tokens", "total_token_count"))
    prompt, completion, total = _reconcile_token_counts(prompt, completion, total)
    return TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def extract_token_usage(payload: Mapping[str, Any]) -> TokenUsage:
    """Extract normalized token usage from Hermes hook kwargs or provider response objects."""
    if not isinstance(payload, Mapping):
        return TokenUsage()

    # Check dedicated usage containers first, then response.usage, then top-level kwargs.
    candidates: list[Any] = []
    for key in ("usage", "token_usage", "usage_metadata", "metrics"):
        if key in payload and payload[key] is not None:
            candidates.append(payload[key])

    response = payload.get("response")
    if response is not None:
        for attr in ("usage", "usage_metadata", "token_usage"):
            nested = _read_field(response, attr)
            if nested is not None:
                candidates.append(nested)

    candidates.append(payload)

    usage = TokenUsage()
    for candidate in candidates:
        extracted = _extract_usage_from_obj(candidate)
        if not extracted.is_empty():
            usage = extracted.merged_with(usage)
            if (
                usage.prompt_tokens is not None
                and usage.completion_tokens is not None
                and usage.total_tokens is not None
            ):
                break
    return usage


def _clean_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def extract_model_info(
    payload: Mapping[str, Any],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract (model, provider, endpoint) from hook kwargs or response metadata."""
    if not isinstance(payload, Mapping):
        return None, None, None

    response = payload.get("response")
    model = _clean_str(payload.get("model")) or _clean_str(_read_field(response, "model"))
    provider = _clean_str(payload.get("provider")) or _clean_str(
        _read_field(response, "provider")
    )
    endpoint = (
        _clean_str(payload.get("endpoint"))
        or _clean_str(payload.get("base_url"))
        or _clean_str(payload.get("api_base"))
        or _clean_str(_read_field(response, "endpoint", "base_url", "api_base"))
    )
    return model, provider, endpoint


def extract_response_text(payload: Mapping[str, Any]) -> str:
    """Extract final assistant text from hook kwargs when available."""
    if not isinstance(payload, Mapping):
        return ""
    for key in ("response_text", "assistant_response", "text", "content"):
        val = payload.get(key)
        if isinstance(val, str):
            return val
    response = payload.get("response")
    if isinstance(response, str):
        return response
    if response is not None:
        text = _read_field(response, "content", "text")
        if isinstance(text, str):
            return text
    return ""


@dataclass
class TurnState:
    """Lightweight mutable state tracked across hooks for one in-flight LLM call."""

    t_start: float
    t_first_token: Optional[float] = None
    t_stream_end: Optional[float] = None
    streaming: bool = False
    chunk_count: int = 0
    output_chars: int = 0
    model: Optional[str] = None
    provider: Optional[str] = None
    endpoint: Optional[str] = None
    session_id: Optional[str] = None
    turn_id: Optional[str] = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    footer_emitted: bool = False
    logged: bool = False

    def update_metadata(
        self,
        *,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        endpoint: Optional[str] = None,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> None:
        if model:
            self.model = model
        if provider:
            self.provider = provider
        if endpoint:
            self.endpoint = endpoint
        if session_id and not self.session_id:
            self.session_id = session_id
        if turn_id and not self.turn_id:
            self.turn_id = turn_id


@dataclass(frozen=True)
class TurnMetrics:
    """Computed performance telemetry for a single completed LLM call."""

    timestamp: str
    plugin_version: str
    session_id: Optional[str]
    turn_id: Optional[str]
    model: Optional[str]
    provider: Optional[str]
    endpoint: Optional[str]
    streaming: bool
    ttft_ms: Optional[float]
    generation_ms: Optional[float]
    total_latency_ms: float
    tokens_per_second: Optional[float]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    tokens_estimated: bool = False
    chunk_count: int = 0
    output_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSONL-friendly dictionary."""
        return {
            "timestamp": self.timestamp,
            "plugin_version": self.plugin_version,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "model": self.model,
            "provider": self.provider,
            "endpoint": self.endpoint,
            "streaming": self.streaming,
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
            "generation_ms": (
                round(self.generation_ms, 2) if self.generation_ms is not None else None
            ),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "tokens_per_second": (
                round(self.tokens_per_second, 2)
                if self.tokens_per_second is not None
                else None
            ),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "tokens_estimated": self.tokens_estimated,
            "chunk_count": self.chunk_count,
            "output_chars": self.output_chars,
        }

    def format_footer(
        self,
        *,
        include_model: bool = False,
        include_token_breakdown: bool = False,
    ) -> str:
        """Render a compact single-line summary, e.g. ``42.8 tok/s | TTFT 180ms | 312 tok | 7.3s``."""
        parts: list[str] = []
        tilde = "~" if self.tokens_estimated else ""

        if include_model and self.model:
            label = f"{self.provider}/{self.model}" if self.provider else self.model
            parts.append(label)

        if self.tokens_per_second is not None:
            parts.append(f"{tilde}{self.tokens_per_second:.1f} tok/s")

        if self.ttft_ms is not None:
            parts.append(f"TTFT {self.ttft_ms:.0f}ms")

        if (
            include_token_breakdown
            and self.prompt_tokens is not None
            and self.completion_tokens is not None
        ):
            total_str = (
                f" ({self.total_tokens} tok)" if self.total_tokens is not None else ""
            )
            parts.append(
                f"{self.prompt_tokens} in / {tilde}{self.completion_tokens} out{total_str}"
            )
        elif self.completion_tokens is not None:
            parts.append(f"{tilde}{self.completion_tokens} tok")
        elif self.total_tokens is not None:
            parts.append(f"{self.total_tokens} tok")
        else:
            parts.append("tok n/a")

        parts.append(_format_duration(self.total_latency_ms))
        return " | ".join(parts)


def _format_duration(duration_ms: float) -> str:
    if duration_ms < 1000.0:
        return f"{duration_ms:.0f}ms"
    return f"{duration_ms / 1000.0:.1f}s"


def compute_turn_metrics(
    state: TurnState,
    *,
    t_end: float,
    usage: Optional[TokenUsage] = None,
    estimate_tokens_fallback: bool = False,
    fallback_text_chars: int = 0,
    timestamp: Optional[str] = None,
) -> TurnMetrics:
    """Compute TurnMetrics from a completed TurnState and end timestamp.

    For streaming responses where first-token timing is captured, ``tokens_per_second``
    excludes TTFT (computed strictly over ``t_end - t_first_token``). For non-streaming
    responses (or single-chunk responses with zero post-first-token duration), throughput
    falls back to total call duration.
    """
    effective_end = state.t_stream_end if state.t_stream_end is not None else t_end
    total_s = max(0.0, effective_end - state.t_start)
    total_latency_ms = total_s * 1000.0

    ttft_ms: Optional[float] = None
    generation_ms: Optional[float] = None
    generation_s: Optional[float] = None

    if state.streaming and state.t_first_token is not None:
        ttft_s = max(0.0, state.t_first_token - state.t_start)
        ttft_ms = ttft_s * 1000.0
        generation_s = max(0.0, effective_end - state.t_first_token)
        generation_ms = generation_s * 1000.0
    else:
        generation_ms = total_latency_ms

    final_usage = state.usage.merged_with(usage) if usage is not None else state.usage
    prompt_tokens = final_usage.prompt_tokens
    completion_tokens = final_usage.completion_tokens
    total_tokens = final_usage.total_tokens
    tokens_estimated = final_usage.estimated

    output_chars = max(state.output_chars, fallback_text_chars)

    if completion_tokens is None and estimate_tokens_fallback and output_chars > 0:
        completion_tokens = max(1, round(output_chars / _CHARS_PER_ESTIMATED_TOKEN))
        tokens_estimated = True
        if total_tokens is None and prompt_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

    tokens_per_second: Optional[float] = None
    if completion_tokens is not None and completion_tokens > 0:
        if state.streaming and generation_s is not None:
            if generation_s > 0.0:
                tokens_per_second = completion_tokens / generation_s
            elif total_s > 0.0:
                # Single-chunk stream edge case where t_first_token == t_end.
                tokens_per_second = completion_tokens / total_s
        elif total_s > 0.0:
            tokens_per_second = completion_tokens / total_s

    ts = timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    return TurnMetrics(
        timestamp=ts,
        plugin_version=PLUGIN_VERSION,
        session_id=state.session_id,
        turn_id=state.turn_id,
        model=state.model,
        provider=state.provider,
        endpoint=state.endpoint,
        streaming=state.streaming,
        ttft_ms=ttft_ms,
        generation_ms=generation_ms,
        total_latency_ms=total_latency_ms,
        tokens_per_second=tokens_per_second,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        tokens_estimated=tokens_estimated,
        chunk_count=state.chunk_count,
        output_chars=output_chars,
    )
