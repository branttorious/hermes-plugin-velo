"""Non-blocking background JSONL writer for tach performance metrics."""

from __future__ import annotations

import atexit
import json
import logging
import queue
import threading
import weakref
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

_STOP_SENTINEL = object()


class _FlushRequest:
    __slots__ = ("event",)

    def __init__(self) -> None:
        self.event = threading.Event()


def _atexit_close(writer_ref: "weakref.ref[AsyncJsonlWriter]") -> None:
    writer = writer_ref()
    if writer is not None:
        try:
            writer.close(timeout=2.0)
        except Exception:
            pass


class AsyncJsonlWriter:
    """Append-only JSONL logger backed by a bounded queue and daemon thread.

    ``emit()`` never performs filesystem I/O on the calling thread and never
    blocks the LLM turn hot path. If the queue reaches capacity, records are
    dropped and counted rather than introducing backpressure latency.
    """

    def __init__(self, path: Path, *, maxsize: int = 1024) -> None:
        self.path = Path(path)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, maxsize))
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._dropped_count = 0
        self._written_count = 0
        self._error_count = 0
        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close(ref)
        atexit.register(self._atexit_cb)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def written_count(self) -> int:
        return self._written_count

    @property
    def error_count(self) -> int:
        return self._error_count

    def _ensure_started(self) -> None:
        if self._thread is not None:
            return
        with self._lock:
            if self._thread is not None or self._closed:
                return
            thread = threading.Thread(
                target=self._run,
                name="tach-jsonl-writer",
                daemon=True,
            )
            thread.start()
            self._thread = thread

    def emit(self, record: Mapping[str, Any]) -> bool:
        """Enqueue a metrics record without blocking. Returns True if queued."""
        if self._closed:
            return False
        self._ensure_started()
        try:
            self._queue.put_nowait(dict(record))
            return True
        except queue.Full:
            self._dropped_count += 1
            return False

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until all previously queued records have been written to disk."""
        with self._lock:
            thread = self._thread
            closed = self._closed
        if thread is None or closed:
            return True
        req = _FlushRequest()
        try:
            self._queue.put(req, timeout=timeout)
        except queue.Full:
            return False
        return req.event.wait(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        """Flush pending records and shut down the background writer thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        if thread is None:
            return
        try:
            self._queue.put(_STOP_SENTINEL, timeout=timeout)
        except queue.Full:
            return
        thread.join(timeout=timeout)

    def _run(self) -> None:
        dir_ready = False
        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                return
            if isinstance(item, _FlushRequest):
                item.event.set()
                continue
            try:
                if not dir_ready:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    dir_ready = True
                line = json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n"
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                self._written_count += 1
            except Exception as exc:
                self._error_count += 1
                logger.warning("tach: failed to append metrics record to %s: %s", self.path, exc)
