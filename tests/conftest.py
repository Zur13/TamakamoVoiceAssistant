# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test helpers: a recording bus and a local file server with ``Range`` (no network, NFR-9)."""

import http.server
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tamakamo.contracts.core import ALL_TOPICS
from tamakamo.contracts.events import Event
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock

ROOT = Path(__file__).resolve().parents[1]


class RecordingBus:
    """A real bus plus a list of everything published, in order."""

    def __init__(self) -> None:
        self.bus = EventBus(SessionClock())
        self.events: list[Event] = []
        self.bus.subscribe("recorder", {ALL_TOPICS: self.events.append})

    def publish(self, event: Event) -> None:
        self.bus.publish(event)

    def subscribe(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self.bus.subscribe(*args, **kwargs)

    def of(self, topic: str) -> list[Event]:
        self.bus.flush()
        return [e for e in self.events if e.topic == topic]

    def close(self) -> None:
        self.bus.close()


@pytest.fixture
def recording_bus() -> Iterator[RecordingBus]:
    rb = RecordingBus()
    yield rb
    rb.close()


@dataclass
class ServerState:
    files: dict[str, bytes] = field(default_factory=dict)
    redirects: dict[str, str] = field(default_factory=dict)
    fail: dict[str, int] = field(default_factory=dict)  # path -> HTTP status to answer
    cut_after: dict[str, int] = field(default_factory=dict)  # path -> drop the connection after n bytes (once)
    ignore_range: set[str] = field(default_factory=set)
    corrupt: set[str] = field(default_factory=set)
    requests: list[tuple[str, str | None]] = field(default_factory=list)  # (path, Range header)
    slow: dict[str, float] = field(default_factory=dict)  # path -> seconds per 64 KiB


class _Handler(http.server.BaseHTTPRequestHandler):
    state: ServerState

    def log_message(self, *args: object) -> None:  # quiet
        pass

    def do_GET(self) -> None:  # noqa: N802
        import time

        state = self.state
        path = self.path.split("?")[0]
        state.requests.append((path, self.headers.get("Range")))
        if path in state.redirects:
            self.send_response(302)
            self.send_header("Location", state.redirects[path])
            self.end_headers()
            return
        if path in state.fail:
            self.send_error(state.fail[path])
            return
        if path not in state.files:
            self.send_error(404)
            return
        body = state.files[path]
        if path in state.corrupt:
            body = bytes(b ^ 0xFF for b in body[:16]) + body[16:]
        start = 0
        rng = self.headers.get("Range")
        if rng and path not in state.ignore_range and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            if start >= len(body):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(body)}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        payload = body[start:]
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        cut = state.cut_after.pop(path, None)
        if cut is not None:
            self.wfile.write(payload[:cut])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        delay = state.slow.get(path)
        step = 64 * 1024
        for i in range(0, len(payload), step):
            try:
                self.wfile.write(payload[i : i + step])
            except (ConnectionError, OSError):
                return
            if delay:
                time.sleep(delay)


@dataclass
class FileServer:
    state: ServerState
    base: str

    def url(self, path: str) -> str:
        return self.base + path


@pytest.fixture
def file_server() -> Iterator[FileServer]:
    state = ServerState()
    handler = type("Handler", (_Handler,), {"state": state})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield FileServer(state, f"http://127.0.0.1:{server.server_address[1]}")
    finally:
        server.shutdown()
        server.server_close()
