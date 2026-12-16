"""Hermes Agent lifecycle hooks and plugin registration for tach."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .config import TachConfig, load_config
from .logger import AsyncJsonlWriter
from .metrics import (
    TurnMetrics,
    TurnState,
    compute_turn_metrics,
    extract_model_info,
    extract_response_text,
    extract_token_usage,
)

logger = logging.getLogger(__name__)

_DEFAULT_SESSION = "__default__"
_MAX_INFLIGHT_STATES = 256
_MAX_PENDING_FOOTERS = 256

CORE_HOOKS = ("pre_llm_call", "post_llm_call", "transform_llm_output")
STREAM_HOOKS = ("on_stream_start", "on_stream_delta", "on_stream_end")


def _session_key(payload: Mapping[str, Any]) -> str:
    raw = payload.get("session_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return _DEFAULT_SESSION


def _turn_key(payload: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    session = _session_key(payload)
    turn_id = payload.get("turn_id")
    if isinstance(turn_id, str) and turn_id.strip():
        return (session, turn_id.strip())
    if isinstance(turn_id, int):
        return (session, str(turn_id))
    return (session, None)


def _extract_delta_text(payload: Mapping[str, Any]) -> str:
    for key in ("delta", "chunk", "text", "content"):
        val = payload.get(key)
        if isinstance(val, str):
            return val
    return ""


class TachPlugin:
    """Lightweight LLM performance tachometer for Hermes Agent."""

    def __init__(
        self,
        config: TachConfig,
        data_dir: Path,
        *,
        clock: Callable[[], float] = time.perf_counter,
        writer: Optional[AsyncJsonlWriter] = None,
    ) -> None:
        self.config = config
        self.data_dir = Path(data_dir)
        self._clock = clock
        self._lock = threading.Lock()

        # In-flight LLM call timing states keyed by (session_id, turn_id).
        self._inflight: OrderedDict[tuple[str, Optional[str]], TurnState] = OrderedDict()
        # Most recent active key per session_id for hooks that omit turn_id.
        self._latest_key_by_session: dict[str, tuple[str, Optional[str]]] = {}
        # Completed metrics awaiting optional footer injection in transform_llm_output.
        self._pending_footer: OrderedDict[str, TurnMetrics] = OrderedDict()
        # Most recent completed TurnMetrics overall (for inspection/testing).
        self._last_metrics: Optional[TurnMetrics] = None

        self.registered_hooks: list[str] = []
        self.streaming_hooks_supported: bool = False

        if writer is not None:
            self._writer: Optional[AsyncJsonlWriter] = writer
        else:
            log_path = self.config.resolve_jsonl_path(self.data_dir)
            self._writer = (
                AsyncJsonlWriter(log_path, maxsize=self.config.log_queue_maxsize)
                if log_path is not None
                else None
            )

    @property
    def last_metrics(self) -> Optional[TurnMetrics]:
        with self._lock:
            return self._last_metrics

    @property
    def writer(self) -> Optional[AsyncJsonlWriter]:
        return self._writer

    def flush(self, timeout: float = 2.0) -> bool:
        if self._writer is None:
            return True
        return self._writer.flush(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        if self._writer is not None:
            self._writer.close(timeout=timeout)

    def _put_inflight_locked(
        self, key: tuple[str, Optional[str]], state: TurnState
    ) -> None:
        self._inflight[key] = state
        self._inflight.move_to_end(key)
        self._latest_key_by_session[key[0]] = key
        while len(self._inflight) > _MAX_INFLIGHT_STATES:
            evicted_key, _ = self._inflight.popitem(last=False)
            if self._latest_key_by_session.get(evicted_key[0]) == evicted_key:
                self._latest_key_by_session.pop(evicted_key[0], None)

    def _find_inflight_locked(
        self, payload: Mapping[str, Any]
    ) -> tuple[Optional[tuple[str, Optional[str]]], Optional[TurnState]]:
        key = _turn_key(payload)
        state = self._inflight.get(key)
        if state is not None:
            return key, state

        # Fallback: match latest active call for this session (e.g. when pre_llm_call
        # lacked turn_id but on_stream_start supplied one, or vice versa).
        session = key[0]
        latest_key = self._latest_key_by_session.get(session)
        if latest_key is not None and latest_key in self._inflight:
            return latest_key, self._inflight[latest_key]

        # Fallback: if session_id was omitted on a streaming hook and only one call is active.
        if session == _DEFAULT_SESSION and len(self._inflight) == 1:
            only_key = next(iter(self._inflight))
            return only_key, self._inflight[only_key]

        return None, None

    def _store_pending_footer_locked(self, session: str, metrics: TurnMetrics) -> None:
        self._pending_footer[session] = metrics
        self._pending_footer.move_to_end(session)
        while len(self._pending_footer) > _MAX_PENDING_FOOTERS:
            self._pending_footer.popitem(last=False)

    def on_pre_llm_call(self, **kwargs: Any) -> None:
        """Start timing before an LLM request is dispatched."""
        if not self.config.enabled:
            return None
        now = self._clock()
        key = _turn_key(kwargs)
        model, provider, endpoint = extract_model_info(kwargs)
        session_id = key[0] if key[0] != _DEFAULT_SESSION else None
        state = TurnState(
            t_start=now,
            model=model,
            provider=provider,
            endpoint=endpoint,
            session_id=session_id,
            turn_id=key[1],
        )
        with self._lock:
            self._put_inflight_locked(key, state)
            self._pending_footer.pop(key[0], None)
        return None

    def on_stream_start(self, **kwargs: Any) -> None:
        """Mark the active LLM call as streaming (or begin timing if pre_llm_call was skipped)."""
        if not self.config.enabled:
            return None
        now = self._clock()
        key = _turn_key(kwargs)
        model, provider, endpoint = extract_model_info(kwargs)
        with self._lock:
            existing_key, state = self._find_inflight_locked(kwargs)
            if state is None:
                session_id = key[0] if key[0] != _DEFAULT_SESSION else None
                state = TurnState(
                    t_start=now,
                    streaming=True,
                    model=model,
                    provider=provider,
                    endpoint=endpoint,
                    session_id=session_id,
                    turn_id=key[1],
                )
                self._put_inflight_locked(key, state)
            else:
                state.streaming = True
                state.update_metadata(
                    model=model,
                    provider=provider,
                    endpoint=endpoint,
                    session_id=key[0] if key[0] != _DEFAULT_SESSION else None,
                    turn_id=key[1],
                )
                # Re-index under the more specific (session_id, turn_id) key if newly known.
                if existing_key is not None and existing_key != key and key[1] is not None:
                    self._inflight.pop(existing_key, None)
                    self._put_inflight_locked(key, state)
        return None

    def on_stream_delta(self, **kwargs: Any) -> None:
        """Capture first-token timestamp (TTFT) and chunk counters with minimal overhead."""
        if not self.config.enabled:
            return None
        delta = _extract_delta_text(kwargs)
        if not delta:
            return None
        now = self._clock()
        delta_len = len(delta)
        with self._lock:
            _, state = self._find_inflight_locked(kwargs)
            if state is None:
                return None
            state.streaming = True
            if state.t_first_token is None:
                state.t_first_token = now
            state.chunk_count += 1
            state.output_chars += delta_len
        return None

    def on_stream_end(self, **kwargs: Any) -> None:
        """Capture exact end-of-stream timestamp before post-processing overhead."""
        if not self.config.enabled:
            return None
        now = self._clock()
        model, provider, endpoint = extract_model_info(kwargs)
        usage = extract_token_usage(kwargs)
        with self._lock:
            _, state = self._find_inflight_locked(kwargs)
            if state is None:
                return None
            state.streaming = True
            state.t_stream_end = now
            state.update_metadata(model=model, provider=provider, endpoint=endpoint)
            if not usage.is_empty():
                state.usage = state.usage.merged_with(usage)
        return None

    def on_post_llm_call(self, **kwargs: Any) -> None:
        """Finalize metrics after an LLM call completes and enqueue optional JSONL log."""
        if not self.config.enabled:
            return None
        now = self._clock()
        model, provider, endpoint = extract_model_info(kwargs)
        usage = extract_token_usage(kwargs)
        response_text = extract_response_text(kwargs)

        with self._lock:
            found_key, state = self._find_inflight_locked(kwargs)
            if state is None:
                # Defensive fallback if post_llm_call fires without pre_llm_call.
                key = _turn_key(kwargs)
                session_id = key[0] if key[0] != _DEFAULT_SESSION else None
                state = TurnState(
                    t_start=now,
                    model=model,
                    provider=provider,
                    endpoint=endpoint,
                    session_id=session_id,
                    turn_id=key[1],
                )
                session = key[0]
            else:
                if found_key is not None:
                    self._inflight.pop(found_key, None)
                    if self._latest_key_by_session.get(found_key[0]) == found_key:
                        self._latest_key_by_session.pop(found_key[0], None)
                    session = found_key[0]
                else:
                    session = _session_key(kwargs)

            state.update_metadata(model=model, provider=provider, endpoint=endpoint)

            metrics = compute_turn_metrics(
                state,
                t_end=now,
                usage=usage,
                estimate_tokens_fallback=self.config.estimate_tokens_fallback,
                fallback_text_chars=len(response_text),
            )
            self._last_metrics = metrics
            if not state.footer_emitted:
                self._store_pending_footer_locked(session, metrics)
            should_log = not state.logged
            state.logged = True

        if should_log and self._writer is not None:
            self._writer.emit(metrics.to_dict())
        return None

    def on_transform_llm_output(
        self,
        response_text: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """Optionally append a compact performance footer to the assistant response."""
        if not self.config.enabled or not self.config.show_footer:
            return None

        text = response_text if isinstance(response_text, str) else extract_response_text(kwargs)
        if not text:
            return None

        session = _session_key(kwargs)
        metrics: Optional[TurnMetrics] = None

        with self._lock:
            metrics = self._pending_footer.pop(session, None)
            if metrics is None and session == _DEFAULT_SESSION and len(self._pending_footer) == 1:
                _, metrics = self._pending_footer.popitem(last=True)

            # Support runtimes where transform_llm_output fires before post_llm_call.
            if metrics is None:
                _, state = self._find_inflight_locked(kwargs)
                if state is not None and not state.footer_emitted:
                    now = self._clock()
                    model, provider, endpoint = extract_model_info(kwargs)
                    usage = extract_token_usage(kwargs)
                    state.update_metadata(model=model, provider=provider, endpoint=endpoint)
                    metrics = compute_turn_metrics(
                        state,
                        t_end=now,
                        usage=usage,
                        estimate_tokens_fallback=self.config.estimate_tokens_fallback,
                        fallback_text_chars=len(text),
                    )
                    state.footer_emitted = True
                    self._last_metrics = metrics

        if metrics is None:
            return None

        footer = metrics.format_footer(
            include_model=self.config.include_model_in_footer,
            include_token_breakdown=self.config.include_token_breakdown,
        )
        return f"{text}{self.config.footer_prefix}{footer}"

    def bind(self, ctx: Any) -> "TachPlugin":
        """Register tach lifecycle hooks onto a Hermes PluginContext."""
        register_hook = getattr(ctx, "register_hook", None)
        if not callable(register_hook):
            raise TypeError("PluginContext must expose a callable register_hook(name, callback)")

        core_map = {
            "pre_llm_call": self.on_pre_llm_call,
            "post_llm_call": self.on_post_llm_call,
            "transform_llm_output": self.on_transform_llm_output,
        }
        stream_map = {
            "on_stream_start": self.on_stream_start,
            "on_stream_delta": self.on_stream_delta,
            "on_stream_end": self.on_stream_end,
        }

        for hook_name, handler in core_map.items():
            register_hook(hook_name, handler)
            self.registered_hooks.append(hook_name)

        stream_ok = 0
        for hook_name, handler in stream_map.items():
            try:
                register_hook(hook_name, handler)
                self.registered_hooks.append(hook_name)
                stream_ok += 1
            except (ValueError, KeyError, NotImplementedError) as exc:
                logger.debug(
                    "tach: streaming hook %r not supported by host (%s); falling back to non-streaming timing",
                    hook_name,
                    exc,
                )

        self.streaming_hooks_supported = stream_ok == len(stream_map)
        return self


def register(
    ctx: Any,
    *,
    clock: Callable[[], float] = time.perf_counter,
    env: Optional[Mapping[str, str]] = None,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> TachPlugin:
    """Hermes Agent plugin entry point."""
    config, data_dir = load_config(ctx, env=env, overrides=config_overrides)
    plugin = TachPlugin(config=config, data_dir=data_dir, clock=clock)
    return plugin.bind(ctx)
