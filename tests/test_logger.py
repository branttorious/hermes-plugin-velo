"""Unit tests for the non-blocking background JSONL metrics writer."""

from __future__ import annotations

import json
import queue
from pathlib import Path

from tach.logger import AsyncJsonlWriter


def test_async_jsonl_writer_creates_dirs_and_appends_records(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "plugin-data" / "tach" / "metrics.jsonl"
    writer = AsyncJsonlWriter(log_path, maxsize=16)

    try:
        assert writer.emit({"model": "model-a", "tokens_per_second": 42.5}) is True
        assert writer.emit({"model": "model-b", "tokens_per_second": 88.1}) is True
        assert writer.flush(timeout=2.0) is True
    finally:
        writer.close(timeout=2.0)

    assert writer.written_count == 2
    assert writer.dropped_count == 0
    assert writer.error_count == 0

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["model"] == "model-a"
    assert json.loads(lines[1])["model"] == "model-b"


def test_async_jsonl_writer_drops_without_blocking_when_queue_full(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics.jsonl"
    writer = AsyncJsonlWriter(log_path, maxsize=1)
    # Prevent worker from starting so the queue stays full deterministically.
    writer._thread = object()  # type: ignore[assignment]
    writer._queue.put_nowait({"already": "full"})

    assert writer.emit({"overflow": True}) is False
    assert writer.dropped_count == 1

    # Reset internal dummy thread so close() exits cleanly.
    writer._thread = None
    writer.close()
    assert isinstance(writer._queue, queue.Queue)
