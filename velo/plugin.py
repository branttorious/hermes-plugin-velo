"""Hermes Agent lifecycle hooks, /velo command, and plugin registration."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .config import VeloConfig, load_config
from .logger import AsyncJsonlWriter
from .metrics import (
    TurnMetrics,
    TurnState,
    compute_turn_metrics,
    extract_model_info,
    extract_response_text,
    extract_token_usage,
    format_last_report,
    format_summary_report,
    has_velo_footer,
)

logger = logging.getLogger(__name__)

_DEFAULT_SESSION = "__default__"
_MAX_INFLIGHT_STATES = 256
_MAX_PENDING_FOOTERS = 256
_MAX_SESSION_RECORDS = 500
_MAX_EMITTED_TURNS = 512
_STALE_ACTIVE_TTL_S = 600.0   # 10 min of zero hook activity -> abandoned turn
_STALE_EMITTED_TTL_S = 60.0   # 60s after footer emitted -> drop if post_llm_call never arrives

CORE_HOOKS = ("pre_llm_call", "post_llm_call", "transform_llm_output")
TOOL_HOOKS = ("pre_tool_call", "post_tool_call")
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


class VeloPlugin:
    """Lightweight LLM performance tachometer for Hermes Agent."""

    def __init__(
        self,
        config: VeloConfig,
        data_dir: Path,
        *,
        clock: Callable[[], float] = time.perf_counter,
        writer: Optional[AsyncJsonlWriter] = None,
    ) -> None:
        self.config = config
        self.data_dir = Path(data_dir)
        self._clock = clock
        self._lock = threading.Lock()

        self._inflight: OrderedDict[tuple[str, Optional[str]], TurnState] = OrderedDict()
        self._latest_key_by_session: dict[str, tuple[str, Optional[str]]] = {}
        self._pending_footer: OrderedDict[str, TurnMetrics] = OrderedDict()
        self._emitted_turn_keys: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._last_metrics: Optional[TurnMetrics] = None
        self._session_records: list[dict[str, Any]] = []

        self.registered_hooks: list[str] = []
        self.streaming_hooks_supported: bool = False
        self.tool_hooks_supported: bool = False
        self.command_registered: bool = False

        self._log_path = self.config.resolve_jsonl_path(self.data_dir)
        if writer is not None:
            self._writer: Optional[AsyncJsonlWriter] = writer
        else:
            self._writer = (
                AsyncJsonlWriter(self._log_path, maxsize=self.config.log_queue_maxsize)
                if self._log_path is not None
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

    def _remove_inflight_locked(self, key: tuple[str, Optional[str]]) -> None:
        self._inflight.pop(key, None)
        if self._latest_key_by_session.get(key[0]) == key:
            self._latest_key_by_session.pop(key[0], None)

    def _prune_stale_locked(self, now: float) -> None:
        stale_keys: list[tuple[str, Optional[str]]] = []
        for key, state in self._inflight.items():
            idle = now - (state.last_activity if state.last_activity is not None else state.t_start)
            ttl = _STALE_EMITTED_TTL_S if state.footer_emitted else _STALE_ACTIVE_TTL_S
            if idle > ttl:
                stale_keys.append(key)
        for key in stale_keys:
            self._remove_inflight_locked(key)

    def _mark_turn_emitted_locked(self, session: str, turn_id: Optional[str], now: float) -> None:
        if not turn_id:
            return
        tk = (session, turn_id)
        self._emitted_turn_keys[tk] = now
        self._emitted_turn_keys.move_to_end(tk)
        while len(self._emitted_turn_keys) > _MAX_EMITTED_TURNS:
            self._emitted_turn_keys.popitem(last=False)

    def _is_turn_emitted_locked(self, session: str, turn_id: Optional[str]) -> bool:
        if not turn_id:
            return False
        return (session, turn_id) in self._emitted_turn_keys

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
        self,
        payload: Mapping[str, Any],
        *,
        allow_emitted: bool = True,
    ) -> tuple[Optional[tuple[str, Optional[str]]], Optional[TurnState]]:
        key = _turn_key(payload)
        state = self._inflight.get(key)
        if state is not None and (allow_emitted or not state.footer_emitted):
            return key, state

        session = key[0]
        latest_key = self._latest_key_by_session.get(session)
        if latest_key is not None and latest_key in self._inflight:
            candidate = self._inflight[latest_key]
            if allow_emitted or not candidate.footer_emitted:
                return latest_key, candidate

        if session == _DEFAULT_SESSION and len(self._inflight) == 1:
            only_key = next(iter(self._inflight))
            candidate = self._inflight[only_key]
            # Never hijack an already-completed turn via anonymous single-entry fallback.
            if not candidate.footer_emitted:
                return only_key, candidate

        return None, None

    def _store_pending_footer_locked(self, session: str, metrics: TurnMetrics) -> None:
        self._pending_footer[session] = metrics
        self._pending_footer.move_to_end(session)
        while len(self._pending_footer) > _MAX_PENDING_FOOTERS:
            self._pending_footer.popitem(last=False)

    def _record_session_metric_locked(self, record: dict[str, Any]) -> None:
        self._session_records.append(record)
        if len(self._session_records) > _MAX_SESSION_RECORDS:
            del self._session_records[: len(self._session_records) - _MAX_SESSION_RECORDS]

    def on_pre_llm_call(self, **kwargs: Any) -> None:
        """Start timing before an LLM request/turn is dispatched."""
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
            self._prune_stale_locked(now)
            self._put_inflight_locked(key, state)
            self._pending_footer.pop(key[0], None)
        return None

    def on_pre_tool_call(self, *args: Any, **kwargs: Any) -> None:
        """Record tool start time so tool execution is separated from LLM TTFT."""
        if not self.config.enabled:
            return None
        now = self._clock()
        with self._lock:
            self._prune_stale_locked(now)
            _, state = self._find_inflight_locked(kwargs, allow_emitted=False)
            if state is not None:
                state.begin_tool(now)
        return None

    def on_post_tool_call(self, *args: Any, **kwargs: Any) -> None:
        """Record tool completion and reset the next LLM call's TTFT start anchor."""
        if not self.config.enabled:
            return None
        now = self._clock()
        with self._lock:
            self._prune_stale_locked(now)
            _, state = self._find_inflight_locked(kwargs, allow_emitted=False)
            if state is not None:
                state.end_tool(now)
        return None

    def on_stream_start(self, **kwargs: Any) -> None:
        """Mark the active LLM call as streaming (or start a clean turn if prior turn emitted)."""
        if not self.config.enabled:
            return None
        now = self._clock()
        key = _turn_key(kwargs)
        model, provider, endpoint = extract_model_info(kwargs)
        with self._lock:
            self._prune_stale_locked(now)
            existing_key, state = self._find_inflight_locked(kwargs, allow_emitted=False)
            if state is None:
                # Start a clean turn (prevents stale tool counts / timestamps from carrying over
                # when an SDK backend emits multiple turns without firing pre_llm_call again).
                session_id = key[0] if key[0] != _DEFAULT_SESSION else None
                prev_model, prev_provider, prev_endpoint = model, provider, endpoint
                prev_key, prev_state = self._find_inflight_locked(kwargs, allow_emitted=True)
                if prev_state is not None:
                    prev_model = prev_model or prev_state.model
                    prev_provider = prev_provider or prev_state.provider
                    prev_endpoint = prev_endpoint or prev_state.endpoint
                    if prev_key is not None:
                        self._remove_inflight_locked(prev_key)
                state = TurnState(
                    t_start=now,
                    streaming=True,
                    model=prev_model,
                    provider=prev_provider,
                    endpoint=prev_endpoint,
                    session_id=session_id,
                    turn_id=key[1],
                )
                state.begin_stream(now)
                self._put_inflight_locked(key, state)
                self._pending_footer.pop(key[0], None)
            else:
                state.begin_stream(now)
                state.update_metadata(
                    model=model,
                    provider=provider,
                    endpoint=endpoint,
                    session_id=key[0] if key[0] != _DEFAULT_SESSION else None,
                    turn_id=key[1],
                )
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
        is_reasoning = kwargs.get("kind") == "reasoning"
        with self._lock:
            _, state = self._find_inflight_locked(kwargs, allow_emitted=False)
            if state is None:
                return None
            state.append_delta(delta, now, is_reasoning=is_reasoning)
        return None

    def on_stream_end(self, **kwargs: Any) -> None:
        """Capture exact end-of-stream timestamp before post-processing overhead."""
        if not self.config.enabled:
            return None
        now = self._clock()
        model, provider, endpoint = extract_model_info(kwargs)
        usage = extract_token_usage(kwargs)
        with self._lock:
            _, state = self._find_inflight_locked(kwargs, allow_emitted=False)
            if state is None:
                return None
            state.streaming = True
            state.t_stream_end = now
            state.touch(now)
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
            self._prune_stale_locked(now)
            found_key, state = self._find_inflight_locked(kwargs, allow_emitted=True)
            if state is None:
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
                    self._remove_inflight_locked(found_key)
                    session = found_key[0]
                else:
                    session = _session_key(kwargs)

            state.update_metadata(model=model, provider=provider, endpoint=endpoint)

            metrics = compute_turn_metrics(
                state,
                t_end=now,
                usage=usage,
                estimate_tokens_fallback=self.config.estimate_tokens_fallback,
                fallback_text=response_text,
            )
            self._last_metrics = metrics
            if not state.footer_emitted and not self._is_turn_emitted_locked(session, state.turn_id):
                self._store_pending_footer_locked(session, metrics)
            should_log = not state.logged
            state.logged = True
            record = metrics.to_dict()
            if should_log:
                self._record_session_metric_locked(record)

        if should_log and self._writer is not None:
            self._writer.emit(record)
        return None

    def on_transform_llm_output(
        self,
        response_text: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """Optionally append a styled performance footer to the assistant response (idempotent)."""
        if not self.config.enabled or not self.config.show_footer:
            return None

        text = response_text if isinstance(response_text, str) else extract_response_text(kwargs)
        if not text:
            return None

        # Never stack duplicate footers if Hermes re-transforms or splits a long response.
        if has_velo_footer(text):
            return None

        now = self._clock()
        session = _session_key(kwargs)
        turn_id = _turn_key(kwargs)[1]
        metrics: Optional[TurnMetrics] = None

        with self._lock:
            self._prune_stale_locked(now)
            if self._is_turn_emitted_locked(session, turn_id):
                return None

            metrics = self._pending_footer.pop(session, None)
            if metrics is None and session == _DEFAULT_SESSION and len(self._pending_footer) == 1:
                _, metrics = self._pending_footer.popitem(last=True)

            if metrics is None:
                _, state = self._find_inflight_locked(kwargs, allow_emitted=False)
                if state is not None and not state.footer_emitted:
                    if state.t_stream_end is None:
                        state.t_stream_end = now
                    state.touch(now)
                    model, provider, endpoint = extract_model_info(kwargs)
                    usage = extract_token_usage(kwargs)
                    state.update_metadata(model=model, provider=provider, endpoint=endpoint)
                    metrics = compute_turn_metrics(
                        state,
                        t_end=now,
                        usage=usage,
                        estimate_tokens_fallback=self.config.estimate_tokens_fallback,
                        fallback_text=text,
                    )
                    state.footer_emitted = True
                    self._last_metrics = metrics
                    turn_id = turn_id or state.turn_id
            else:
                turn_id = turn_id or metrics.turn_id

            if metrics is not None:
                self._mark_turn_emitted_locked(session, turn_id, now)

        if metrics is None:
            return None

        footer = metrics.format_footer(
            style=self.config.footer_style,
            show_speed_icon=self.config.show_speed_icon,
            include_model=self.config.include_model_in_footer,
            include_token_breakdown=self.config.include_token_breakdown,
        )
        return f"{text}{self.config.footer_prefix}{footer}"

    def _read_jsonl_history(self, limit: int = 2000) -> list[dict[str, Any]]:
        path = self._log_path or (self.data_dir / "metrics.jsonl")
        if not path.is_file():
            return []
        records: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        records.append(parsed)
        except Exception as exc:
            logger.warning("velo: failed to read history from %s: %s", path, exc)
            return []
        if len(records) > limit:
            return records[-limit:]
        return records

    def handle_command(self, raw_args: str = "", *args: Any, **kwargs: Any) -> str:
        """Handle the ``/velo [last | history | reset]`` slash command."""
        sub = (raw_args or "").strip().lower().split()
        cmd = sub[0] if sub else "summary"

        if cmd == "last":
            return format_last_report(self.last_metrics)

        if cmd == "reset":
            with self._lock:
                self._session_records.clear()
                self._last_metrics = None
            return "Cleared in-memory `velo` session stats (historical JSONL log preserved)."

        if cmd in ("history", "all", "log"):
            self.flush(timeout=1.0)
            records = self._read_jsonl_history()
            return format_summary_report(records, title="Velo — All-Time Model Leaderboard")

        with self._lock:
            records = list(self._session_records)
        if not records:
            history = self._read_jsonl_history()
            if history:
                return format_summary_report(history, title="Velo — Model Leaderboard (History)")
        return format_summary_report(records, title="Velo — Session Performance")

    def bind(self, ctx: Any) -> "VeloPlugin":
        """Register velo lifecycle hooks and /velo command onto a Hermes PluginContext."""
        register_hook = getattr(ctx, "register_hook", None)
        if not callable(register_hook):
            raise TypeError("PluginContext must expose a callable register_hook(name, callback)")

        core_map = {
            "pre_llm_call": self.on_pre_llm_call,
            "post_llm_call": self.on_post_llm_call,
            "transform_llm_output": self.on_transform_llm_output,
        }
        tool_map = {
            "pre_tool_call": self.on_pre_tool_call,
            "post_tool_call": self.on_post_tool_call,
        }
        stream_map = {
            "on_stream_start": self.on_stream_start,
            "on_stream_delta": self.on_stream_delta,
            "on_stream_end": self.on_stream_end,
        }

        for hook_name, handler in core_map.items():
            register_hook(hook_name, handler)
            self.registered_hooks.append(hook_name)

        tool_ok = 0
        for hook_name, handler in tool_map.items():
            try:
                register_hook(hook_name, handler)
                self.registered_hooks.append(hook_name)
                tool_ok += 1
            except (ValueError, KeyError, NotImplementedError) as exc:
                logger.debug("velo: tool hook %r not supported by host (%s)", hook_name, exc)
        self.tool_hooks_supported = tool_ok == len(tool_map)

        stream_ok = 0
        for hook_name, handler in stream_map.items():
            try:
                register_hook(hook_name, handler)
                self.registered_hooks.append(hook_name)
                stream_ok += 1
            except (ValueError, KeyError, NotImplementedError) as exc:
                logger.debug(
                    "velo: streaming hook %r not supported by host (%s); falling back to non-streaming timing",
                    hook_name,
                    exc,
                )
        self.streaming_hooks_supported = stream_ok == len(stream_map)

        for method_name in ("register_command", "register_slash_command"):
            register_cmd = getattr(ctx, method_name, None)
            if callable(register_cmd):
                try:
                    register_cmd(
                        name="velo",
                        handler=self.handle_command,
                        description="Show LLM tok/s, TTFT, and model benchmark stats.",
                        args_hint="[last | history | reset]",
                    )
                    self.command_registered = True
                    break
                except TypeError:
                    try:
                        register_cmd("velo", self.handle_command)
                        self.command_registered = True
                        break
                    except Exception as exc:
                        logger.debug("velo: %s failed: %s", method_name, exc)
                except Exception as exc:
                    logger.debug("velo: %s failed: %s", method_name, exc)

        return self


def register(
    ctx: Any,
    *,
    clock: Callable[[], float] = time.perf_counter,
    env: Optional[Mapping[str, str]] = None,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> VeloPlugin:
    """Hermes Agent plugin entry point."""
    config, data_dir = load_config(ctx, env=env, overrides=config_overrides)
    plugin = VeloPlugin(config=config, data_dir=data_dir, clock=clock)
    return plugin.bind(ctx)
