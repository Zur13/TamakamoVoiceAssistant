# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The session clock and the cancellation token."""

import threading
import time
from collections.abc import Callable


class SessionClock:
    """Seconds since session start on ``time.monotonic`` (contract ``Clock``)."""

    def __init__(self, start: float | None = None) -> None:
        self._start = time.monotonic() if start is None else start

    @property
    def start(self) -> float:
        """The ``time.monotonic`` value of session time 0."""
        return self._start

    def now(self) -> float:
        return time.monotonic() - self._start


class CancelFlag:
    """Thread-safe cancellation token (contract ``CancelToken``)."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def on_cancel(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if not self._event.is_set():
                self._callbacks.append(callback)
                return
        callback()

    def cancel(self) -> None:
        """Set the token; run the registered callbacks once, on this thread."""
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback()
