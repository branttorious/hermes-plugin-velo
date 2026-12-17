"""Timing math, token usage extraction, BPE estimation, rich footers, and /velo reports."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Any, Mapping, Optional, Sequence

from .config import PLUGIN_VERSION

_CHARS_PER_ESTIMATED_TOKEN = 4.0
_BPE_APPROX_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]|\n")
_GENERIC_PROVIDERS = frozenset({"custom", "default", "unknown", "generic"})
_MAX_STREAM_TEXT_BYTES = 524_288  # 512 KiB cap for in-memory BPE estimation buffer
# Buffered burst-flush threshold: physically implausible streaming rate over <150ms.
_BURST_FLUSH_MAX_GEN_S = 0.15
_BURST_FLUSH_MIN_TOKENS = 50
_BURST_FLUSH_MAX_TPS = 2500.0
# Detects a trailing velo footer (rich, compact, or minimal) to keep transform idempotent.
_TRAILING_FOOTER_RE = re.compile(
    r"(?:^|\n)(?:>\s*)?(?:[⚡🚀🟢🟡🐢⏱️]\s*)?(?:\*\*`)?~?\d+(?:\.\d+)?\s+tok/s(?:`\*\*)?"
    r"(?:\s*[·|]\s*`?(?:TTFT\s+\d+ms|\d+ms|~?\d+\s+tok|tok\s+n/a).*$)",
    re.MULTILINE,
)
_TRAILING_NA_FOOTER_RE = re.compile(
    r"(?:^|\n)(?:>\s*)?(?:⏱️\s*\*\*`velo`\*\*\s*·\s*)?(?:`?TTFT\s+\d+ms`?\s*[·|]\s*)?`?tok\s+n/a`?\s*[·|]\s*`?\d",
    re.MULTILINE,
)


def has_velo_footer(text: str) -> bool:
    """Return True if ``text`` already ends with a rendered velo telemetry footer."""
    if not text:
        return False
    tail = text.rstrip()[-320:]
    last_line = tail.rsplit("\n", 1)[-1].strip()
    if not last_line:
        return False
    return bool(_TRAILING_FOOTER_RE.search(last_line) or _TRAILING_NA_FOOTER_RE.search(last_line))

_TIKTOKEN_ENC: Any = None
_TIKTOKEN_CHECKED: bool = False


def _get_tiktoken_encoder() -> Any:
    global _TIKTOKEN_ENC, _TIKTOKEN_CHECKED
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            import tiktoken  # type: ignore[import-not-found]

            try:
                _TIKTOKEN_ENC = tiktoken.get_encoding("o200k_base")
            except Exception:
                _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def estimate_token_count(text: str = "", *, char_count: int = 0) -> int:
    """Estimate token count when a provider omits usage metadata.

    Uses ``tiktoken`` if installed in the environment; otherwise falls back to
    a fast, zero-dependency subword heuristic calibrated for English and code.
    """
    if text:
        enc = _get_tiktoken_encoder()
        if enc is not None:
            try:
                return max(1, len(enc.encode(text, disallowed_special=())))
            except Exception:
                pass
        pieces = _BPE_APPROX_RE.findall(text)
        if pieces:
            est = 0
            for piece in pieces:
                length = len(piece)
                if length <= 6:
                    est += 1
                else:
                    est += math.ceil(length / 4.0)
            char_floor = round(len(text) / 4.5)
            return max(1, est, char_floor)
        return max(1, round(len(text) / _CHARS_PER_ESTIMATED_TOKEN))

    if char_count > 0:
        return max(1, round(char_count / _CHARS_PER_ESTIMATED_TOKEN))
    return 0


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
    """Lightweight mutable state tracked across hooks for one in-flight agent turn."""

    t_start: float
    t_call_start: Optional[float] = None
    t_stream_start: Optional[float] = None
    t_first_token: Optional[float] = None
    t_stream_end: Optional[float] = None
    last_activity: Optional[float] = None
    streaming: bool = False
    stream_count: int = 0
    chunk_count: int = 0
    output_chars: int = 0
    reasoning_chars: int = 0
    tool_calls: int = 0
    tool_time_s: float = 0.0
    _tool_starts: list[float] = field(default_factory=list)
    _stream_chunks: list[str] = field(default_factory=list)
    _stream_chunks_len: int = 0
    model: Optional[str] = None
    provider: Optional[str] = None
    endpoint: Optional[str] = None
    session_id: Optional[str] = None
    turn_id: Optional[str] = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    footer_emitted: bool = False
    logged: bool = False

    def __post_init__(self) -> None:
        if self.t_call_start is None:
            self.t_call_start = self.t_start
        if self.last_activity is None:
            self.last_activity = self.t_start

    def touch(self, now: float) -> None:
        self.last_activity = now

    def append_delta(self, delta: str, now: float, *, is_reasoning: bool = False) -> None:
        self.streaming = True
        self.last_activity = now
        if self.t_first_token is None:
            self.t_first_token = now
        delta_len = len(delta)
        self.chunk_count += 1
        self.output_chars += delta_len
        if is_reasoning:
            self.reasoning_chars += delta_len
        if self._stream_chunks_len < _MAX_STREAM_TEXT_BYTES:
            remaining = _MAX_STREAM_TEXT_BYTES - self._stream_chunks_len
            snippet = delta if delta_len <= remaining else delta[:remaining]
            self._stream_chunks.append(snippet)
            self._stream_chunks_len += len(snippet)

    def streamed_text(self) -> str:
        if not self._stream_chunks:
            return ""
        return "".join(self._stream_chunks)

    def _reset_stream_buffers(self) -> None:
        self.t_first_token = None
        self.t_stream_end = None
        self.chunk_count = 0
        self.output_chars = 0
        self.reasoning_chars = 0
        self._stream_chunks.clear()
        self._stream_chunks_len = 0

    def begin_stream(self, now: float) -> None:
        """Start (or restart) tracking the active streamed LLM response."""
        self.last_activity = now
        # Any unclosed pre_tool_call timers must have finished before the model resumes streaming.
        if self._tool_starts:
            self._tool_starts.clear()
        if self.stream_count > 0 and self.t_stream_end is not None:
            self.t_call_start = max(self.t_call_start or self.t_start, self.t_stream_end)
            self._reset_stream_buffers()
        self.streaming = True
        self.stream_count += 1
        self.t_stream_start = now

    def begin_tool(self, now: float) -> None:
        self.last_activity = now
        self.tool_calls += 1
        self._tool_starts.append(now)

    def end_tool(self, now: float) -> None:
        self.last_activity = now
        if self._tool_starts:
            started = self._tool_starts.pop()
            self.tool_time_s += max(0.0, now - started)
        self.t_call_start = now
        self._reset_stream_buffers()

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


def _speed_icon(tokens_per_second: Optional[float]) -> str:
    if tokens_per_second is None:
        return "⏱️"
    if tokens_per_second >= 60.0:
        return "⚡"
    if tokens_per_second >= 30.0:
        return "🚀"
    if tokens_per_second >= 12.0:
        return "🟢"
    if tokens_per_second >= 5.0:
        return "🟡"
    return "🐢"


def _format_duration(duration_ms: float) -> str:
    if duration_ms < 1000.0:
        return f"{duration_ms:.0f}ms"
    seconds = duration_ms / 1000.0
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_sec = int(round(seconds))
    if total_sec < 3600:
        mins, secs = divmod(total_sec, 60)
        return f"{mins}m {secs}s" if secs else f"{mins}m"
    hours, rem = divmod(total_sec, 3600)
    mins = rem // 60
    return f"{hours}h {mins}m" if mins else f"{hours}h"


def _format_model_label(model: Optional[str], provider: Optional[str]) -> Optional[str]:
    if not model:
        return None
    if provider and provider.lower() not in _GENERIC_PROVIDERS and "/" not in model:
        return f"{provider}/{model}"
    return model


@dataclass(frozen=True)
class TurnMetrics:
    """Computed performance telemetry for a single completed LLM call/turn."""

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
    call_latency_ms: Optional[float] = None
    chars_per_second: Optional[float] = None
    tool_calls: int = 0
    tool_time_ms: float = 0.0
    buffered_stream: bool = False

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
            "buffered_stream": self.buffered_stream,
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
            "generation_ms": (
                round(self.generation_ms, 2) if self.generation_ms is not None else None
            ),
            "call_latency_ms": (
                round(self.call_latency_ms, 2) if self.call_latency_ms is not None else None
            ),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "tokens_per_second": (
                round(self.tokens_per_second, 2)
                if self.tokens_per_second is not None
                else None
            ),
            "chars_per_second": (
                round(self.chars_per_second, 2)
                if self.chars_per_second is not None
                else None
            ),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "tokens_estimated": self.tokens_estimated,
            "chunk_count": self.chunk_count,
            "output_chars": self.output_chars,
            "tool_calls": self.tool_calls,
            "tool_time_ms": round(self.tool_time_ms, 2),
        }

    def format_footer(
        self,
        *,
        style: str = "compact",
        show_speed_icon: bool = True,
        include_model: bool = False,
        include_token_breakdown: bool = False,
    ) -> str:
        """Render the response telemetry footer in ``rich``, ``compact``, or ``minimal`` style."""
        if style == "rich":
            return self._format_rich(
                show_speed_icon=show_speed_icon,
                include_model=include_model,
                include_token_breakdown=include_token_breakdown,
            )
        if style == "minimal":
            return self._format_minimal(show_speed_icon=show_speed_icon)
        return self._format_compact(
            include_model=include_model,
            include_token_breakdown=include_token_breakdown,
        )

    def _token_fragment(self, *, include_token_breakdown: bool) -> str:
        tilde = "~" if self.tokens_estimated else ""
        if (
            include_token_breakdown
            and self.prompt_tokens is not None
            and self.completion_tokens is not None
        ):
            total_str = (
                f" ({self.total_tokens} tok)" if self.total_tokens is not None else ""
            )
            return f"{self.prompt_tokens} in / {tilde}{self.completion_tokens} out{total_str}"
        if self.completion_tokens is not None:
            return f"{tilde}{self.completion_tokens} tok"
        if self.total_tokens is not None:
            return f"{self.total_tokens} tok"
        return "tok n/a"

    def _format_compact(
        self,
        *,
        include_model: bool = False,
        include_token_breakdown: bool = False,
    ) -> str:
        parts: list[str] = []
        tilde = "~" if self.tokens_estimated else ""

        if include_model:
            label = _format_model_label(self.model, self.provider)
            if label:
                parts.append(label)

        if self.tokens_per_second is not None:
            parts.append(f"{tilde}{self.tokens_per_second:.1f} tok/s")

        if self.ttft_ms is not None:
            parts.append(f"TTFT {self.ttft_ms:.0f}ms")

        parts.append(self._token_fragment(include_token_breakdown=include_token_breakdown))

        if self.tool_calls > 0:
            if self.generation_ms is not None:
                parts.append(f"gen {_format_duration(self.generation_ms)}")
            parts.append(f"tools {_format_duration(self.tool_time_ms)} ({self.tool_calls})")
            parts.append(f"turn {_format_duration(self.total_latency_ms)}")
        else:
            parts.append(_format_duration(self.total_latency_ms))

        return " | ".join(parts)

    def _format_rich(
        self,
        *,
        show_speed_icon: bool = True,
        include_model: bool = True,
        include_token_breakdown: bool = False,
    ) -> str:
        tilde = "~" if self.tokens_estimated else ""
        pills: list[str] = []

        if self.tokens_per_second is not None:
            speed_str = f"**`{tilde}{self.tokens_per_second:.1f} tok/s`**"
            if show_speed_icon:
                pills.append(f"{_speed_icon(self.tokens_per_second)} {speed_str}")
            else:
                pills.append(speed_str)
        elif show_speed_icon:
            pills.append("⏱️ **`velo`**")

        if self.ttft_ms is not None:
            pills.append(f"`TTFT {self.ttft_ms:.0f}ms`")

        pills.append(f"`{self._token_fragment(include_token_breakdown=include_token_breakdown)}`")

        if self.tool_calls > 0:
            if self.generation_ms is not None:
                pills.append(f"`gen {_format_duration(self.generation_ms)}`")
            pills.append(f"`tools {_format_duration(self.tool_time_ms)} ({self.tool_calls})`")
            pills.append(f"`turn {_format_duration(self.total_latency_ms)}`")
        else:
            pills.append(f"`{_format_duration(self.total_latency_ms)}`")

        if include_model:
            label = _format_model_label(self.model, self.provider)
            if label:
                pills.append(f"*`{label}`*")

        return "> " + " · ".join(pills)

    def _format_minimal(self, *, show_speed_icon: bool = True) -> str:
        tilde = "~" if self.tokens_estimated else ""
        parts: list[str] = []
        if self.tokens_per_second is not None:
            prefix = f"{_speed_icon(self.tokens_per_second)} " if show_speed_icon else ""
            parts.append(f"{prefix}{tilde}{self.tokens_per_second:.1f} tok/s")
        if self.ttft_ms is not None:
            parts.append(f"{self.ttft_ms:.0f}ms")
        parts.append(self._token_fragment(include_token_breakdown=False))
        return " · ".join(parts)


def compute_turn_metrics(
    state: TurnState,
    *,
    t_end: float,
    usage: Optional[TokenUsage] = None,
    estimate_tokens_fallback: bool = True,
    fallback_text: str = "",
    fallback_text_chars: int = 0,
    timestamp: Optional[str] = None,
) -> TurnMetrics:
    """Compute TurnMetrics from a completed TurnState and end timestamp."""
    effective_end = state.t_stream_end if state.t_stream_end is not None else t_end
    call_start = state.t_call_start if state.t_call_start is not None else state.t_start

    total_s = max(0.0, effective_end - state.t_start)
    total_latency_ms = total_s * 1000.0
    call_s = max(0.0, effective_end - call_start)
    call_latency_ms = call_s * 1000.0

    ttft_ms: Optional[float] = None
    generation_ms: Optional[float] = None
    generation_s: Optional[float] = None

    if state.streaming and state.t_first_token is not None:
        ttft_s = max(0.0, state.t_first_token - call_start)
        ttft_ms = ttft_s * 1000.0
        generation_s = max(0.0, effective_end - state.t_first_token)
        generation_ms = generation_s * 1000.0
    else:
        generation_ms = call_latency_ms

    final_usage = state.usage.merged_with(usage) if usage is not None else state.usage
    prompt_tokens = final_usage.prompt_tokens
    completion_tokens = final_usage.completion_tokens
    total_tokens = final_usage.total_tokens
    tokens_estimated = final_usage.estimated

    # Prefer exact text captured during the active stream so a multi-segment response_text
    # passed to transform_llm_output never inflates throughput of a short tail stream.
    streamed_text = state.streamed_text()
    if state.streaming and state.output_chars > 0:
        output_chars = state.output_chars
        estimation_text = streamed_text or (
            fallback_text if len(fallback_text) <= state.output_chars * 1.5 else ""
        )
    else:
        text_len = max(len(fallback_text), fallback_text_chars)
        output_chars = max(state.output_chars, text_len)
        estimation_text = fallback_text or streamed_text

    if completion_tokens is None and estimate_tokens_fallback and output_chars > 0:
        completion_tokens = estimate_token_count(estimation_text, char_count=output_chars)
        tokens_estimated = True
        if total_tokens is None and prompt_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

    # Detect buffered burst-flush streams (e.g. DirectSDK/proxy buffering a full 1000-token
    # reply and flushing all chunks in 30-50ms) so tok/s doesn't spike to 20,000+ tok/s.
    buffered_stream = False
    if (
        state.streaming
        and generation_s is not None
        and generation_s > 0.0
        and generation_s < _BURST_FLUSH_MAX_GEN_S
        and completion_tokens is not None
        and completion_tokens >= _BURST_FLUSH_MIN_TOKENS
        and (completion_tokens / generation_s) > _BURST_FLUSH_MAX_TPS
        and call_s > generation_s
    ):
        buffered_stream = True
        ttft_ms = None
        generation_s = call_s
        generation_ms = call_latency_ms

    rate_s: Optional[float] = None
    if state.streaming and generation_s is not None:
        if generation_s > 0.0:
            rate_s = generation_s
        elif call_s > 0.0:
            rate_s = call_s
    elif call_s > 0.0:
        rate_s = call_s

    tokens_per_second: Optional[float] = None
    if completion_tokens is not None and completion_tokens > 0 and rate_s is not None:
        tokens_per_second = completion_tokens / rate_s

    chars_per_second: Optional[float] = None
    if output_chars > 0 and rate_s is not None:
        chars_per_second = output_chars / rate_s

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
        call_latency_ms=call_latency_ms,
        chars_per_second=chars_per_second,
        tool_calls=state.tool_calls,
        tool_time_ms=state.tool_time_s * 1000.0,
        buffered_stream=buffered_stream,
    )


def format_last_report(metrics: Optional[TurnMetrics]) -> str:
    """Format a detailed diagnostic breakdown for ``/velo last``."""
    if metrics is None:
        return "No LLM calls recorded in this session yet."

    tilde = "~" if metrics.tokens_estimated else ""
    label = _format_model_label(metrics.model, metrics.provider) or "unknown"
    icon = _speed_icon(metrics.tokens_per_second)
    tps = f"{tilde}{metrics.tokens_per_second:.1f} tok/s" if metrics.tokens_per_second is not None else "n/a"
    cps = f"{metrics.chars_per_second:.0f} ch/s" if metrics.chars_per_second is not None else "n/a"
    ttft = f"{metrics.ttft_ms:.0f}ms" if metrics.ttft_ms is not None else "n/a (non-streaming)"
    gen = _format_duration(metrics.generation_ms) if metrics.generation_ms is not None else "n/a"
    tok_src = "estimated" if metrics.tokens_estimated else "provider"

    lines = [
        f"### {icon} Velo — Last Turn",
        f"- **Model:** `{label}`" + (f" (`{metrics.endpoint}`)" if metrics.endpoint else ""),
        f"- **Throughput:** **`{tps}`** ({cps})",
        f"- **TTFT:** `{ttft}` · **Generation:** `{gen}` · **Total Turn:** `{_format_duration(metrics.total_latency_ms)}`",
    ]
    if metrics.tool_calls > 0:
        lines.append(
            f"- **Tools:** `{metrics.tool_calls}` call(s), `{_format_duration(metrics.tool_time_ms)}` total"
        )
    lines.append(
        f"- **Tokens ({tok_src}):** prompt `{metrics.prompt_tokens if metrics.prompt_tokens is not None else 'n/a'}`"
        f" · completion `{tilde}{metrics.completion_tokens if metrics.completion_tokens is not None else 'n/a'}`"
        f" · total `{metrics.total_tokens if metrics.total_tokens is not None else 'n/a'}`"
    )
    lines.append(
        f"- **Stream:** `{'yes' if metrics.streaming else 'no'}` · chunks `{metrics.chunk_count}` · chars `{metrics.output_chars}`"
    )
    return "\n".join(lines)


def format_summary_report(
    records: Sequence[Mapping[str, Any]],
    *,
    title: str = "Velo — Model Performance Summary",
) -> str:
    """Format a Markdown benchmark leaderboard across models for ``/velo``."""
    if not records:
        return f"### ⏱️ {title}\nNo metrics recorded yet. Send a message first!"

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        label = _format_model_label(
            rec.get("model") if isinstance(rec.get("model"), str) else None,
            rec.get("provider") if isinstance(rec.get("provider"), str) else None,
        ) or "unknown"
        groups[label].append(rec)

    rows: list[tuple[float, str]] = []
    for label, items in groups.items():
        tps_vals = [
            float(r["tokens_per_second"])
            for r in items
            if isinstance(r.get("tokens_per_second"), (int, float))
        ]
        ttft_vals = [
            float(r["ttft_ms"])
            for r in items
            if isinstance(r.get("ttft_ms"), (int, float))
        ]
        tok_vals = [
            int(r["completion_tokens"])
            for r in items
            if isinstance(r.get("completion_tokens"), (int, float))
        ]
        any_est = any(bool(r.get("tokens_estimated")) for r in items)
        tilde = "~" if any_est else ""

        avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else None
        peak_tps = max(tps_vals) if tps_vals else None
        med_ttft = median(ttft_vals) if ttft_vals else None
        total_out = sum(tok_vals) if tok_vals else None

        icon = _speed_icon(avg_tps)
        avg_str = f"{icon} {tilde}{avg_tps:.1f}" if avg_tps is not None else "n/a"
        peak_str = f"{tilde}{peak_tps:.1f}" if peak_tps is not None else "n/a"
        ttft_str = f"{med_ttft:.0f}ms" if med_ttft is not None else "n/a"
        tok_str = f"{tilde}{total_out}" if total_out is not None else "n/a"

        row_md = f"| `{label}` | {len(items)} | {avg_str} | {peak_str} | {ttft_str} | {tok_str} |"
        rows.append((avg_tps if avg_tps is not None else -1.0, row_md))

    rows.sort(key=lambda pair: pair[0], reverse=True)

    lines = [
        f"### ⚡ {title}",
        "| Model | Calls | Avg tok/s | Peak tok/s | Med TTFT | Out Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(row for _, row in rows)
    lines.append("")
    lines.append("*Tip: `/velo last` for last turn · `/velo history` for all-time JSONL · `/velo reset` to clear session*")
    return "\n".join(lines)
