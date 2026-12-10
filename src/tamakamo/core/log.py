# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The log: events, timings and errors as JSON lines, without request text (SEC-3, RUN-7).

Records are flat ``{"t": …, "kind": …, …}`` (architecture 5.1). Bus events are written from a
subscription to every topic; other records (pipeline-internal events, timings, Python log records)
through ``write``. The log is not the history and never holds audio.

**Privacy policy.** Fields that carry request or answer text are replaced by their length unless
``privacy.log_text`` is on: ``{"text": null, "text_len": 42}``. The fields are listed in
``TEXT_FIELDS``; a test checks that every event field of type text is either listed or known to hold
no user text.
"""

import json
import logging
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from tamakamo.contracts.common import Clock
from tamakamo.contracts.core import ALL_TOPICS, Envelope, EventBus, Subscription
from tamakamo.core.records import event_record, to_record

TEXT_FIELDS: Mapping[str, tuple[str, ...]] = {
    "request.received": ("data.text",),
    "result.say": ("text",),
    "result.show": ("text",),
    "result.done": ("message",),
    "result.error": ("message",),
}
"""Per topic, dotted paths of fields that may hold request or answer text."""

LOG_NAME = "tamakamo.jsonl"


def redact(record: dict[str, Any], paths: tuple[str, ...]) -> dict[str, Any]:
    """Replace text fields by their length, in place; returns the record."""
    for path in paths:
        parts = path.split(".")
        node: Any = record
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        leaf = parts[-1]
        if isinstance(node, dict) and isinstance(node.get(leaf), str):
            node[f"{leaf}_len"] = len(node[leaf])
            node[leaf] = None
    return record


class AppLog:
    """Writes the log file with size rotation (``tamakamo.jsonl``, ``tamakamo.1.jsonl`` …)."""

    def __init__(
        self,
        logs_dir: Path,
        clock: Clock,
        log_text: Callable[[], bool] = lambda: False,
        max_bytes: int = 5_000_000,
        backups: int = 5,
    ) -> None:
        self.logs_dir = logs_dir
        self.path = logs_dir / LOG_NAME
        self._clock = clock
        self._log_text = log_text
        self._max_bytes = max_bytes
        self._backups = backups
        self._lock = threading.Lock()
        self._subscription: Subscription | None = None

    def tail(self, limit: int) -> list[dict[str, Any]]:
        """The newest ``limit`` records of the current file, oldest first (the Log page). The log holds
        no audio or history and no request text unless SEC-3 debug logging is on."""
        with self._lock:
            try:
                with self.path.open("rb") as f:
                    f.seek(0, 2)
                    size = f.tell()
                    f.seek(max(0, size - 512 * 1024))
                    lines = f.read().decode("utf-8", errors="replace").splitlines()
            except OSError:
                return []
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                out.append(record)
        return out

    def attach(self, bus: EventBus) -> None:
        """Log every bus event."""
        self._subscription = bus.subscribe("log", {ALL_TOPICS: self._on_envelope}, envelopes=True)

    def write(self, kind: str, **fields: Any) -> None:
        """A record that is not a bus event: pipeline events, timings, errors. Never pass user text."""
        record = {"t": round(self._clock.now(), 4), "kind": kind}
        record.update(to_record(fields))
        self._append(record)

    def _on_envelope(self, envelope: Envelope) -> None:
        record = event_record(envelope)
        record["t"] = round(record["t"], 4)
        if not self._log_text():
            redact(record, TEXT_FIELDS.get(envelope.topic, ()))
        self._append(record)

    def _append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size + len(line) > self._max_bytes:
                self._rotate()
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)

    def _rotate(self) -> None:
        for index in range(self._backups - 1, 0, -1):
            src = self.logs_dir / f"tamakamo.{index}.jsonl"
            if src.exists():
                src.replace(self.logs_dir / f"tamakamo.{index + 1}.jsonl")
        self.path.replace(self.logs_dir / "tamakamo.1.jsonl")


class LogHandler(logging.Handler):
    """Routes Python logging into the app log as ``{"kind": "log", "level", "logger", "message"}``.

    Code must not put user text into log messages; this handler cannot tell text from codes.
    """

    def __init__(self, app_log: AppLog, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._app_log = app_log

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                message += f" [{type(record.exc_info[1]).__name__}]"
            self._app_log.write("log", level=record.levelname, logger=record.name, message=message)
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)
