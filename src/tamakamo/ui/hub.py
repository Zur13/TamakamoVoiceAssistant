# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Live updates for the open pages over WebSocket (architecture 5.5, section 6.12).

Messages to a page (JSON): ``state`` (application state and listening pause), ``devices`` (input and
output labels, sent when they change), ``tasks`` (running background tasks), ``history`` (a change,
with the changed exchange), ``language`` (the interface language changed: reload the strings) and
``level`` (raw-microphone level in dBFS, or null while idle). A page asks for the level with
``{"type": "level", "on": true}``; only while some page asks is ``InputAdmin.level()`` read, about 10
times a second (section 6.12). Level messages are never logged; no audio ever reaches this module.
"""

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from tamakamo.contracts.core import EventBus, Subscription
from tamakamo.contracts.events import AppState, HistoryChanged, InputState, SettingsChanged
from tamakamo.ui.api import UiApi, entry_json
from tamakamo.ui.websocket import WebSocket

log = logging.getLogger(__name__)

LEVEL_PERIOD_S = 0.1
QUEUE_MAX = 200
"""Messages waiting for one page; past this the page is disconnected (it reconnects and rereads)."""
LEVEL_BACKLOG = 20
"""A level reading is dropped while this many messages already wait for the page."""
ALIVE_S = 15.0
"""Every page gets ``{"type": "alive"}`` this often; a page that hears nothing for three periods
reconnects and rereads (a connection can die without either side being told)."""


class _Client:
    """One open page with its own sender thread: a page that stops reading (a frozen background tab)
    delays only itself, never the other pages (found live on 2026-12-11: the chat updated a minute late)."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.level = False
        self._queue: queue.Queue[str | None] = queue.Queue(QUEUE_MAX)
        self._thread = threading.Thread(target=self._run, name="ui-send", daemon=True)
        self._thread.start()

    def offer(self, text: str, droppable: bool = False) -> None:
        if self.ws.closed:
            return
        if droppable and self._queue.qsize() >= LEVEL_BACKLOG:
            return  # a level reading is worthless late
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            log.info("a page stopped reading; it is disconnected and rereads everything when it comes back")
            self.ws.abort()

    def stop(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            self.ws.abort()

    def _run(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:
                return
            if not self.ws.send(text):
                self.ws.abort()  # the reading side ends too, so the page reconnects
                return


class PageHub:
    def __init__(self, bus: EventBus, api: UiApi, level: Callable[[], float | None] | None = None) -> None:
        self._bus = bus
        self._api = api
        self._level = level
        self._lock = threading.Lock()
        self._clients: dict[WebSocket, _Client] = {}
        self._devices: dict[str, Any] | None = None
        self._level_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._subscription: Subscription | None = None

    def start(self) -> None:
        threading.Thread(target=self._alive_loop, name="ui-alive", daemon=True).start()
        self._subscription = self._bus.subscribe("ui", {
            "app.state": self._on_state,
            "input.state": self._on_input,
            "task.state": lambda _: self._broadcast({"type": "tasks", "tasks": self._api.task_list()}),
            "history.changed": self._on_history,
            "settings.changed": self._on_settings,
            "audio.devices_changed": lambda _: self._push_devices(),
            "component.progress": lambda e: self._broadcast({"type": "component", "id": e.component_id,
                                                             "done": e.done_bytes, "total": e.total_bytes}),
            "component.state": lambda e: self._broadcast({"type": "component", "id": e.component_id,
                                                          "state": e.state, "error": e.reason}),
            # the wizard's spoken check (FRS-9) follows a request's stages: codes and ids only, never text
            "request.received": lambda e: self._broadcast({"type": "request", "kind": "received", "request_id": e.request_id,
                                                           "command_id": e.command_id, "aborted": e.aborted,
                                                           "data": e.data is not None and bool(e.data.text),
                                                           "data_error": e.data.error if e.data is not None else None}),
            "llm.first_token": lambda e: self._broadcast({"type": "request", "kind": "first_token", "request_id": e.request_id}),
            "result.error": lambda e: self._broadcast({"type": "request", "kind": "error", "request_id": e.request_id, "code": e.code}),
            "result.done": lambda e: self._broadcast({"type": "request", "kind": "done", "request_id": e.request_id}),
            "speech.done": lambda e: self._broadcast({"type": "request", "kind": "spoken", "request_id": e.request_id}),
        })  # fmt: skip

    def close(self) -> None:
        self._stop.set()
        if self._subscription is not None:
            self._subscription.close()
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.stop()
            client.ws.abort()

    # --- one page --------------------------------------------------------------------------------

    def serve(self, ws: WebSocket) -> None:
        """Runs on the connection's thread until the page goes away; sending runs on the page's own
        sender thread."""
        client = _Client(ws)
        with self._lock:
            self._clients[ws] = client
            count = len(self._clients)
        started = time.monotonic()
        browser = getattr(ws, "browser", "")
        log.info("page connected%s (%d open)", f" ({browser})" if browser else "", count)
        try:
            client.offer(json.dumps(self._state_message()))
            client.offer(json.dumps({"type": "devices", **self._api.devices()}))
            client.offer(json.dumps({"type": "tasks", "tasks": self._api.task_list()}))
            while True:
                text = ws.receive()
                if text is None:
                    break
                self._on_message(ws, text)
        finally:
            with self._lock:
                self._clients.pop(ws, None)
                count = len(self._clients)
            client.stop()
            log.info("page disconnected after %.0f s (%d open)", time.monotonic() - started, count)

    def _on_message(self, ws: WebSocket, text: str) -> None:
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            return
        if isinstance(message, dict) and message.get("type") == "level":
            with self._lock:
                if ws in self._clients:
                    self._clients[ws].level = bool(message.get("on"))
            self._ensure_level_thread()

    # --- events ----------------------------------------------------------------------------------

    def _state_message(self) -> dict[str, Any]:
        return {"type": "state", "state": self._api.b.app_state(), "paused": self._api.paused()}

    def _on_state(self, event: AppState) -> None:
        self._broadcast({"type": "state", "state": event.state, "paused": self._api.paused()})

    def _on_input(self, event: InputState) -> None:
        self._broadcast({"type": "state", "state": self._api.b.app_state(), "paused": event.paused})
        self._push_devices()

    def _on_history(self, event: HistoryChanged) -> None:
        message: dict[str, Any] = {"type": "history", "change": event.change, "entry_id": event.entry_id}
        history = self._api.b.history
        if event.entry_id is not None and event.change in ("added", "updated") and history is not None:
            entry = history.entry(event.entry_id)
            message["entry"] = entry_json(entry) if entry is not None else None
        self._broadcast(message)

    def _on_settings(self, event: SettingsChanged) -> None:
        if "ui.language" in event.keys:
            self._broadcast({"type": "language", "language": self._api.language()})
        if any(key.startswith("audio.") for key in event.keys):
            self._push_devices()

    def _push_devices(self) -> None:
        devices = self._api.devices()
        with self._lock:
            if devices == self._devices:
                return
            self._devices = devices
        self._broadcast({"type": "devices", **devices})

    def _broadcast(self, message: dict[str, Any], only_level: bool = False) -> None:
        """Never blocks: each page has its own queue and sender thread."""
        text = json.dumps(message, ensure_ascii=False)
        with self._lock:
            clients = [c for c in self._clients.values() if c.level or not only_level]
        for client in clients:
            client.offer(text, droppable=only_level)

    def _alive_loop(self) -> None:
        while not self._stop.wait(ALIVE_S):
            self._broadcast({"type": "alive"})

    # --- input level (section 6.12) --------------------------------------------------------------

    def _ensure_level_thread(self) -> None:
        if self._level is None:
            return
        with self._lock:
            wanted = any(c.level for c in self._clients.values())
            running = self._level_thread is not None and self._level_thread.is_alive()
            if not wanted or running:
                return
            self._level_thread = threading.Thread(target=self._level_loop, name="ui-level", daemon=True)
            self._level_thread.start()

    def _level_loop(self) -> None:
        assert self._level is not None
        while not self._stop.wait(LEVEL_PERIOD_S):
            with self._lock:
                if not any(c.level for c in self._clients.values()):
                    self._level_thread = None
                    return
            try:
                value = self._level()
            except Exception:  # noqa: BLE001 - a failing read shows an idle meter
                value = None
            self._broadcast({"type": "level", "db": None if value is None else round(float(value), 1)}, only_level=True)
