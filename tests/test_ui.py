# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Local pages (D5, SEC-4, architecture 5.5 and 8): server checks, WebSocket, page API and live updates."""

import base64
import http.client
import json
import os
import socket
import struct
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from tamakamo.contracts.common import Answer, DeviceStatus, RequestData, Segment
from tamakamo.contracts.events import HistoryChanged, RequestCancel, SettingsChanged, TaskState
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.platform import AutostartState
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.ui.api import Confirmations, UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import ApiRequest, UiServer
from tamakamo.ui.websocket import WebSocket, accept_key

# --- fakes -----------------------------------------------------------------------------------------


def entry(i: int, **changes: Any) -> HistoryEntry:
    base = dict(id=f"e{i}", request_id=f"r{i}", t=f"2026-12-10T10:0{i}:00+01:00", source="voice", command_id="echo",
                title="Echo", phrase="echo", data=RequestData(f"hello <b>{i}</b>", "en"),
                answer=Answer((Segment("en", f"hello {i}"),)), status="done", t_answer="2026-12-10T10:00:01+01:00")  # fmt: skip
    base.update(changes)
    return HistoryEntry(**base)  # type: ignore[arg-type]


@dataclass
class FakeHistory:
    entries: list[HistoryEntry] = field(default_factory=lambda: [entry(1), entry(2), entry(3)])
    calls: list[str] = field(default_factory=list)

    def page(self, before_id: str | None, limit: int = 50) -> list[HistoryEntry]:
        items = self.entries
        if before_id is not None:
            items = items[: [e.id for e in items].index(before_id)]
        return items[-limit:]

    def delete(self, entry_id: str, part: str) -> None:
        self.calls.append(f"delete:{entry_id}:{part}")
        self.entries = [e for e in self.entries if e.id != entry_id]

    def clear(self) -> None:
        self.calls.append("clear")
        self.entries = []

    def new_dialog(self) -> None:
        self.calls.append("new_dialog")

    def set_storage(self, enabled: bool, save_to_disk: bool, max_entries: int) -> None: ...

    def search(self, text: str) -> list[HistoryEntry]:
        return [e for e in self.entries if text in (e.data.text if e.data else "")]

    def export(self, entry_ids: list[str]) -> str:
        return "\n".join(entry_ids)

    def entry(self, entry_id: str) -> HistoryEntry | None:
        return next((e for e in self.entries if e.id == entry_id), None)

    def boundaries(self) -> list[tuple[str, str | None]]:
        return [("2026-12-10T10:01:30+01:00", "e2")]


class FakeInput:
    def __init__(self) -> None:
        self.paused = False
        self.level_value: float | None = -20.0
        self.level_reads = 0

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def device(self) -> DeviceStatus:
        return DeviceStatus("Microphone (USB)", True)

    def level(self) -> float | None:
        self.level_reads += 1
        return self.level_value


class FakeOutput:
    def __init__(self) -> None:
        self.status = DeviceStatus("Speakers (USB)", False, False)

    def device(self) -> DeviceStatus:
        return self.status


class FakeAutostart:
    def __init__(self) -> None:
        self.current = AutostartState(False, "no_entry")

    def state(self) -> AutostartState:
        return self.current

    def set(self, enabled: bool) -> None:
        self.current = AutostartState(True) if enabled else AutostartState(False, "no_entry")


class FakeSettings:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {"ui.language": "en", "languages.data": ["en"]}
        self.version = 1

    def get(self, path: str, default: Any = None) -> Any:
        return self.data.get(path, default)

    def snapshot(self) -> dict[str, Any]:
        return dict(self.data)

    def update(self, changes: dict[str, Any]) -> list[Any]:
        if changes.get("ui.language") == "xx":
            return ["bad language"]
        self.data.update(changes)
        return []


STRINGS = {
    "en": {"confirm.history_delete_request": "Delete it?", "confirm.history_delete_answer": "Delete the answer?",
           "confirm.history_clear": "Delete all {count}?", "language.name.en": "English", "language.name.ru": "Russian"},
    "ru": {"language.name.ru": "Русский"},
}  # fmt: skip


@dataclass
class Rig:
    server: UiServer
    api: UiApi
    hub: PageHub
    bus: EventBus
    history: FakeHistory
    input: FakeInput
    output: FakeOutput
    settings: FakeSettings
    autostart: FakeAutostart
    opened: list[str]
    texts: list[tuple[str, str | None, str | None]]

    def request(self, method: str, path: str, body: Any = None, *, token: bool = True,
                headers: dict[str, str] | None = None) -> tuple[int, Any, http.client.HTTPResponse]:  # fmt: skip
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        sent = {"Host": f"127.0.0.1:{self.server.port}"}
        if token:
            sent["X-Tamakamo-Token"] = self.server.token
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        sent.update(headers or {})
        conn.request(method, path, body=data, headers=sent)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        kind = response.getheader("Content-Type") or ""
        if kind.startswith("application/json"):
            return response.status, json.loads(raw), response
        text = kind.startswith(("text/", "image/svg"))
        return response.status, raw.decode("utf-8") if text else raw, response


@pytest.fixture
def rig() -> Iterator[Rig]:
    bus = EventBus(SessionClock())
    history, inp, out, settings, autostart = FakeHistory(), FakeInput(), FakeOutput(), FakeSettings(), FakeAutostart()
    opened: list[str] = []
    texts: list[tuple[str, str | None, str | None]] = []

    class Commands:
        def tasks(self) -> list[Any]:
            return []

        def stop_task(self, task_id: str) -> None:
            opened.append(f"stop:{task_id}")

    def submit(command_id: str, text: str | None, language: str | None) -> str:
        texts.append((command_id, text, language))
        return "text-1"

    backends = UiBackends(
        bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
        strings=lambda lang: {**STRINGS["en"], **STRINGS.get(lang, {})},
        text=lambda key, lang: {**STRINGS["en"], **STRINGS.get(lang, {})}.get(key, key),
        app_state=lambda: "idle", missing=lambda: [], input=inp, output=out, commands=Commands(),  # type: ignore[arg-type]
        command_list=lambda: [("echo", "Echo"), ("question", "Question")], submit_text=submit,
        history=history, autostart=autostart, open_uri=opened.append,  # type: ignore[arg-type]
    )  # fmt: skip
    api = UiApi(backends)
    hub = PageHub(bus, api, level=inp.level)
    hub.start()
    server = UiServer(api.routes(), hub.serve, port=0)
    server.start()
    try:
        yield Rig(server, api, hub, bus, history, inp, out, settings, autostart, opened, texts)
    finally:
        hub.close()
        server.stop()
        bus.close()


# --- a raw WebSocket client ------------------------------------------------------------------------


class Client:
    def __init__(self, port: int, protocols: str, origin: str | None = None, host: str | None = None) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [
            "GET /ws HTTP/1.1", f"Host: {host or f'127.0.0.1:{port}'}", "Upgrade: websocket", "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13", f"Sec-WebSocket-Protocol: {protocols}",
        ]  # fmt: skip
        if origin is not None:
            lines.append(f"Origin: {origin}")
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        self.file = self.sock.makefile("rb")
        status = self.file.readline().decode()
        self.status = int(status.split()[1])
        self.headers: dict[str, str] = {}
        while (line := self.file.readline().decode().strip()) != "":
            name, _, value = line.partition(":")
            self.headers[name.lower()] = value.strip()
        self.expected_accept = accept_key(key)

    def send(self, text: str) -> None:
        payload = text.encode()
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(struct.pack("!BB", 0x81, 0x80 | len(payload)) + mask + masked)

    def receive(self) -> dict[str, Any]:
        b0, b1 = self.file.read(2)
        length = b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack("!H", self.file.read(2))
        payload = self.file.read(length)
        assert b0 & 0x0F == 1, payload
        return json.loads(payload)

    def until(self, kind: str, timeout: float = 5.0) -> dict[str, Any]:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            message = self.receive()
            if message["type"] == kind:
                return message
        raise AssertionError(f"no {kind} message")

    def close(self) -> None:
        self.file.close()
        self.sock.close()


# --- server checks (SEC-4, section 8) --------------------------------------------------------------


def test_pages_need_no_token_but_carry_a_strict_policy(rig: Rig) -> None:
    types = {"/static/background.png": "image/png", "/static/logo.png": "image/png", "/static/icons.css": "text/css; charset=utf-8"}
    for path, kind in types.items():
        status, _, response = rig.request("GET", path, token=False)
        assert status == 200 and response.getheader("Content-Type") == kind, path
    for path in ("/", "/settings", "/static/common.js", "/static/style.css"):
        status, body, response = rig.request("GET", path, token=False)
        assert status == 200, path
        policy = response.getheader("Content-Security-Policy") or ""
        assert "script-src 'self'" in policy and "frame-ancestors 'none'" in policy
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert response.getheader("Access-Control-Allow-Origin") is None


def test_the_api_needs_the_token_except_the_interface_strings(rig: Rig) -> None:
    assert rig.request("GET", "/api/state", token=False)[0] == 403
    assert rig.request("GET", "/api/state", headers={"X-Tamakamo-Token": "wrong"})[0] == 403
    assert rig.request("GET", "/api/state")[0] == 200
    status, body, _ = rig.request("GET", "/api/locales?language=ru", token=False)
    assert status == 200 and body["strings"]["language.name.ru"] == "Русский"


def test_a_foreign_host_or_origin_is_refused(rig: Rig) -> None:
    assert rig.request("GET", "/api/state", headers={"Host": f"evil.example:{rig.server.port}"})[0] == 403
    assert rig.request("GET", "/", token=False, headers={"Host": "127.0.0.1:1"})[0] == 403  # DNS rebinding
    assert rig.request("POST", "/api/cancel", {}, headers={"Origin": "http://evil.example"})[0] == 403
    assert rig.request("POST", "/api/cancel", {}, headers={"Origin": f"http://localhost:{rig.server.port}"})[0] == 200


def test_a_simple_form_post_cannot_act(rig: Rig) -> None:
    """A cross-site form can send text/plain without custom headers; both are refused."""
    status = rig.request("POST", "/api/cancel", None, token=False, headers={"Content-Type": "text/plain"})[0]
    assert status == 403
    status = rig.request("POST", "/api/cancel", None, headers={"Content-Type": "text/plain"})[0]
    assert status == 415


def test_static_files_are_a_closed_list(rig: Rig) -> None:
    for path in ("/static/../server.py", "/static/server.py", "/static/missing.js", "/static/..%2fapi.py", "/etc/passwd"):
        assert rig.request("GET", path, token=False)[0] == 404, path


def test_unknown_routes_and_methods(rig: Rig) -> None:
    assert rig.request("GET", "/api/nothing")[0] == 404
    assert rig.request("PUT", "/api/state", {})[0] == 405
    assert rig.request("POST", "/api/listening", {"paused": "yes"})[0] == 400


def test_the_server_binds_loopback_only_and_exclusively(rig: Rig) -> None:
    other = socket.socket()
    with pytest.raises(OSError):
        other.bind(("127.0.0.1", rig.server.port))
    other.close()
    second = UiServer([], lambda ws: None, port=rig.server.port, ports_to_try=20)  # as the app; nearby ports may be busy
    second.start()
    try:
        assert second.port != rig.server.port  # the next free port
    finally:
        second.stop()
    assert rig.server.url("/settings") == f"http://127.0.0.1:{rig.server.port}/settings#token={rig.server.token}"


# --- WebSocket ------------------------------------------------------------------------------------


def test_websocket_needs_origin_and_the_token_protocol(rig: Rig) -> None:
    port = rig.server.port
    origin = f"http://127.0.0.1:{port}"
    for refused in (
        Client(port, f"tamakamo, token.{rig.server.token}"),  # no Origin
        Client(port, f"tamakamo, token.{rig.server.token}", origin="http://evil.example"),
        Client(port, "tamakamo, token.wrong", origin=origin),
        Client(port, f"tamakamo, token.{rig.server.token}", origin=origin, host="evil.example"),
    ):
        assert refused.status == 403 and refused.headers.get("connection") == "close"
        refused.close()
    client = Client(port, f"tamakamo, token.{rig.server.token}", origin=origin)
    try:
        assert client.status == 101
        assert client.headers["sec-websocket-accept"] == client.expected_accept
        assert client.headers["sec-websocket-protocol"] == "tamakamo"
        assert client.receive() == {"type": "state", "state": "idle", "paused": False}
        assert client.receive()["type"] == "devices"
        assert client.receive() == {"type": "tasks", "tasks": []}
    finally:
        client.close()


def connect(rig: Rig) -> Client:
    port = rig.server.port
    client = Client(port, f"tamakamo, token.{rig.server.token}", origin=f"http://127.0.0.1:{port}")
    for _ in range(3):
        client.receive()  # state, devices, tasks
    return client


def test_level_is_read_only_while_a_page_asks(rig: Rig) -> None:
    client = connect(rig)
    try:
        time.sleep(0.3)
        assert rig.input.level_reads == 0
        client.send(json.dumps({"type": "level", "on": True}))
        assert client.until("level")["db"] == -20.0
        rig.input.level_value = None
        assert client.until("level") == {"type": "level", "db": None} or client.until("level")["db"] is None
        client.send(json.dumps({"type": "level", "on": False}))
        time.sleep(0.4)
        reads = rig.input.level_reads
        time.sleep(0.4)
        assert rig.input.level_reads == reads  # nobody asks: nothing is read
    finally:
        client.close()


def test_events_reach_the_page(rig: Rig) -> None:
    client = connect(rig)
    try:
        rig.bus.publish(HistoryChanged("updated", "e2"))
        message = client.until("history")
        assert message["entry"]["id"] == "e2" and message["entry"]["data"] == "hello <b>2</b>"  # text, the page inserts as text
        rig.bus.publish(TaskState("t1", "music", "Music", "running", "2026-12-10T10:00:00+01:00"))
        assert client.until("tasks")["tasks"] == []
        rig.bus.publish(SettingsChanged(("ui.language",), 2))
        assert client.until("language")["language"] == "en"
        rig.output.status = DeviceStatus("Headphones", False, True)
        rig.bus.publish(SettingsChanged(("audio.output_device",), 3))
        devices = client.until("devices")
        assert devices["output"] == {"name": "Headphones", "follows_default": False, "missing": True}
    finally:
        client.close()


def test_frames_from_the_page_must_be_masked(rig: Rig) -> None:
    client = connect(rig)
    try:
        client.sock.sendall(struct.pack("!BB", 0x81, 2) + b"{}")  # unmasked
        b0, b1 = client.file.read(2)
        assert b0 & 0x0F == 0x8  # close
        assert struct.unpack("!H", client.file.read(b1 & 0x7F))[0] == 1002
    finally:
        client.close()


# --- page API ------------------------------------------------------------------------------------


def test_state_controls_and_text_requests(rig: Rig) -> None:
    status, body, _ = rig.request("GET", "/api/state")
    assert body["state"] == "idle" and body["configured"] is True and body["text_input"] is True
    assert body["devices"]["input"] == {"name": "Microphone (USB)", "follows_default": True, "missing": False}
    cancels: list[RequestCancel] = []
    rig.bus.subscribe("test", {"request.cancel": cancels.append})
    assert rig.request("POST", "/api/cancel", {})[0] == 200
    rig.bus.flush()
    assert cancels and cancels[0].by == "ui"
    assert rig.request("POST", "/api/listening", {"paused": True})[1] == {"paused": True} and rig.input.paused
    assert rig.request("POST", "/api/text", {"command_id": "rm", "text": "x"})[0] == 400  # only listed commands
    assert rig.request("POST", "/api/text", {"command_id": "echo", "text": " hi "})[1] == {"request_id": "text-1"}
    assert rig.texts == [("echo", "hi", "en")]
    assert rig.request("POST", "/api/tasks/t1/stop", {})[0] == 200 and rig.opened == ["stop:t1"]


def test_history_page_search_and_export(rig: Rig) -> None:
    body = rig.request("GET", "/api/history?limit=2")[1]
    assert [e["id"] for e in body["entries"]] == ["e2", "e3"]
    assert body["boundaries"] == [{"t": "2026-12-10T10:01:30+01:00", "before": "e2"}]
    assert body["entries"][0]["answer"] == [{"language": "en", "text": "hello 2"}]
    assert [e["id"] for e in rig.request("GET", "/api/history?before=e3")[1]["entries"]] == ["e1", "e2"]
    assert [e["id"] for e in rig.request("GET", "/api/history/search?q=%3Cb%3E1")[1]["entries"]] == ["e1"]
    status, text, response = rig.request("POST", "/api/history/export", {"ids": ["e1", "e3"]})
    assert status == 200 and text == "e1\ne3"
    assert response.getheader("Content-Disposition") == 'attachment; filename="tamakamo-history.txt"'
    assert rig.request("POST", "/api/history/new_dialog", {})[0] == 200 and rig.history.calls == ["new_dialog"]


def test_deleting_and_clearing_history_take_two_steps(rig: Rig) -> None:
    status, body, _ = rig.request("DELETE", "/api/history/e1?part=answer")
    assert status == 409 and body["effect"] == "Delete the answer?" and rig.history.calls == []
    other = rig.request("DELETE", "/api/history/e1?part=request", headers={"X-Tamakamo-Confirm": body["confirm"]})
    assert other[0] == 409 and rig.history.calls == []  # an id confirms only its own operation
    first = rig.request("DELETE", "/api/history/e1?part=answer")[1]["confirm"]
    assert rig.request("DELETE", "/api/history/e1?part=answer", headers={"X-Tamakamo-Confirm": first})[0] == 200
    assert rig.history.calls == ["delete:e1:answer"]
    assert rig.request("DELETE", "/api/history/e1?part=answer", headers={"X-Tamakamo-Confirm": first})[0] == 404
    status, body, _ = rig.request("POST", "/api/history/clear", {})
    assert status == 409 and body["effect"] == "Delete all 2?"
    assert rig.request("POST", "/api/history/clear", {}, headers={"X-Tamakamo-Confirm": body["confirm"]})[0] == 200
    assert rig.history.calls[-1] == "clear"


def test_confirmations_expire() -> None:
    now = [0.0]
    confirmations = Confirmations(ttl_s=10, clock=lambda: now[0])
    request = ApiRequest("POST", "/x", {}, {}, None)
    first = confirmations.check(request, "op", "effect")
    assert first is not None and first.status == 409
    now[0] = 11
    request.confirm = first.body["confirm"]
    assert confirmations.check(request, "op", "effect") is not None  # expired: asks again


def test_interface_language_and_autostart(rig: Rig) -> None:
    body = rig.request("GET", "/api/general")[1]
    assert body == {"language": "en", "languages": [{"code": "en", "name": "English"}, {"code": "ru", "name": "Русский"}]}
    assert rig.request("PUT", "/api/general", {"language": "de"})[0] == 400  # en and ru in v1 (LNG-10)
    assert rig.request("PUT", "/api/general", {"language": "ru"})[0] == 200 and rig.settings.data["ui.language"] == "ru"
    assert rig.request("GET", "/api/autostart")[1] == {"available": True, "enabled": False, "reason": "no_entry"}
    rig.autostart.current = AutostartState(False, "disabled_by_user")  # changed outside the app (AC-17)
    assert rig.request("GET", "/api/autostart")[1]["reason"] == "disabled_by_user"
    assert rig.request("PUT", "/api/autostart", {"enabled": True})[1]["enabled"] is True
    assert rig.request("POST", "/api/autostart/windows_settings", {})[0] == 200
    assert rig.opened == ["ms-settings:startupapps"]


# --- WebSocket frames -----------------------------------------------------------------------------


class Pipe:
    def __init__(self, data: bytes = b"") -> None:
        self.data = bytearray(data)
        self.out = bytearray()

    def read(self, n: int) -> bytes:
        chunk = bytes(self.data[:n])
        del self.data[:n]
        return chunk

    def write(self, data: bytes) -> None:
        self.out += data

    def flush(self) -> None: ...


def masked(opcode: int, payload: bytes, fin: bool = True) -> bytes:
    mask = b"\x01\x02\x03\x04"
    head = bytes([(0x80 if fin else 0) | opcode])
    n = len(payload)
    head += bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack("!H", n)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def test_websocket_fragments_ping_and_limits() -> None:
    pipe = Pipe(masked(0x1, "при".encode(), fin=False) + masked(0x9, b"hi") + masked(0x0, "вет".encode()))
    ws = WebSocket(pipe, pipe)  # type: ignore[arg-type]
    assert ws.receive() == "привет"
    assert bytes(pipe.out) == b"\x8a\x02hi"  # the pong
    big = Pipe(masked(0x1, b"x" * 300))
    ws = WebSocket(big, big, max_message=100)  # type: ignore[arg-type]
    assert ws.receive() is None and big.out[:2] == b"\x88\x02" and struct.unpack("!H", big.out[2:4])[0] == 1009
    binary = Pipe(masked(0x2, b"\x00"))
    ws = WebSocket(binary, binary)  # type: ignore[arg-type]
    assert ws.receive() is None and struct.unpack("!H", binary.out[2:4])[0] == 1003
    ws = WebSocket(Pipe(), Pipe())  # type: ignore[arg-type]
    assert ws.receive() is None and ws.closed  # the page went away


def test_sending_long_messages_uses_extended_lengths() -> None:
    pipe = Pipe()
    ws = WebSocket(pipe, pipe)  # type: ignore[arg-type]
    assert ws.send("a" * 70000)
    assert pipe.out[:2] == b"\x81\x7f" and struct.unpack("!Q", pipe.out[2:10])[0] == 70000
    ws.close()
    assert not ws.send("late")


def test_threads_end_with_the_hub(rig: Rig) -> None:
    client = connect(rig)
    client.send(json.dumps({"type": "level", "on": True}))
    client.until("level")
    rig.hub.close()
    time.sleep(0.3)
    assert not any(t.name == "ui-level" and t.is_alive() for t in threading.enumerate())
    client.close()


def test_page_element_ids_are_unique() -> None:
    """The scripts find elements by id; a second element with the same id hides the first (it happened)."""
    import re
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / "src" / "tamakamo" / "ui" / "static"
    for page, script in (("index.html", "main.js"), ("settings.html", "settings.js")):
        ids = re.findall(r'\bid="([^"]+)"', (static / page).read_text(encoding="utf-8"))
        assert sorted({i for i in ids if ids.count(i) > 1}) == [], page
        used = set(re.findall(r'\$\("([a-z0-9-]+)"\)', (static / script).read_text(encoding="utf-8")))
        assert sorted(used - set(ids)) == [], f"{script} looks for elements {page} does not have"


# --- a page that stops reading (2026-12-11: the chat updated a minute late) -------------------------------


class PageWs:
    """A page's socket for ``PageHub.serve``: ``stuck`` sends block like a frozen background tab."""

    def __init__(self, stuck: bool = False) -> None:
        self.closed = False
        self.aborted = False
        self.sent: list[dict[str, Any]] = []
        self._stuck = threading.Event()
        if not stuck:
            self._stuck.set()
        self._incoming: list[str | None] = []
        self._wake = threading.Condition()

    def send(self, text: str) -> bool:
        self._stuck.wait(30)
        if self.closed:
            return False
        self.sent.append(json.loads(text))
        return True

    def receive(self) -> str | None:
        with self._wake:
            self._wake.wait_for(lambda: self._incoming, 30)
            return self._incoming.pop(0) if self._incoming else None

    def push(self, text: str | None) -> None:
        with self._wake:
            self._incoming.append(text)
            self._wake.notify_all()

    def abort(self) -> None:
        self.aborted = self.closed = True
        self._stuck.set()
        self.push(None)

    def close(self) -> None:
        self.closed = True


def serve(hub: PageHub, ws: PageWs) -> threading.Thread:
    thread = threading.Thread(target=hub.serve, args=(ws,), daemon=True)
    thread.start()
    return thread


def test_a_page_that_stops_reading_delays_no_other_page(rig: Rig, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from tamakamo.ui import hub as hub_module

    monkeypatch.setattr(hub_module, "QUEUE_MAX", 20, raising=False)
    hub = PageHub(rig.bus, rig.api, level=lambda: -30.0)
    stuck, live = PageWs(stuck=True), PageWs()
    threads = [serve(hub, stuck), serve(hub, live)]
    stuck.push(json.dumps({"type": "level", "on": True}))  # it also wants the level, at 10 a second
    end = time.monotonic() + 5
    while time.monotonic() < end and len(hub._clients) < 2:
        time.sleep(0.01)
    started = time.monotonic()
    hub._broadcast({"type": "history", "change": "added", "entry_id": "e1"})
    while time.monotonic() - started < 2 and not any(m.get("entry_id") == "e1" for m in live.sent):
        time.sleep(0.01)
    assert any(m.get("entry_id") == "e1" for m in live.sent) and time.monotonic() - started < 1  # at once
    time.sleep(1.0)  # level readings pile up for the stuck page: dropped, never a reason to disconnect it
    assert not stuck.aborted
    for i in range(30):  # real updates overflow its queue: it is disconnected and will reconnect
        hub._broadcast({"type": "history", "change": "updated", "entry_id": f"u{i}"})
        time.sleep(0.01)
    assert stuck.aborted and not live.aborted
    end = time.monotonic() + 2
    while time.monotonic() < end and not any(m.get("entry_id") == "u29" for m in live.sent):
        time.sleep(0.01)
    assert [m["entry_id"] for m in live.sent if m.get("type") == "history"] == ["e1"] + [f"u{i}" for i in range(30)]
    live.push(None)
    for thread in threads:
        thread.join(5)
    assert not any(thread.is_alive() for thread in threads) and hub._clients == {}
    hub.close()


def test_a_write_to_a_page_that_stopped_reading_gives_up() -> None:
    """A frozen page cannot hold a write: it fails after the send time limit; ``abort`` then closes the
    connection towards the page, which reconnects, and its reading thread ends when the page closes."""
    from tamakamo.ui.websocket import limit_send_time

    server, peer = socket.socketpair()
    try:
        limit_send_time(server, 0.5)
        ws = WebSocket(server.makefile("rb"), server.makefile("wb"), sock=server)
        started = time.monotonic()
        while ws.send("x" * 60_000) and time.monotonic() - started < 20:
            pass  # the peer never reads: the buffers fill, then the write times out
        assert ws.closed and time.monotonic() - started < 20
    finally:
        peer.close()
        server.close()
    server, peer = socket.socketpair()
    try:
        ws = WebSocket(server.makefile("rb"), server.makefile("wb"), sock=server)
        reader = threading.Thread(target=ws.receive, daemon=True)
        reader.start()
        ws.abort()
        peer.settimeout(5)
        assert peer.recv(10) == b""  # the page sees the connection end
        peer.close()  # and closes its side, as a browser does before reconnecting
        reader.join(5)
        assert not reader.is_alive()
    finally:
        server.close()


def test_pages_get_a_heartbeat_and_connections_are_logged(rig: Rig, monkeypatch, caplog) -> None:  # type: ignore[no-untyped-def]
    """A page that hears nothing for three heartbeats reconnects and rereads (common.js): a connection
    can die without either side being told. Connections are logged with the browser family only."""
    import logging

    from tamakamo.ui import hub as hub_module
    from tamakamo.ui.server import _browser

    monkeypatch.setattr(hub_module, "ALIVE_S", 0.05)
    hub = PageHub(rig.bus, rig.api)
    with caplog.at_level(logging.INFO, logger="tamakamo.ui.hub"):
        hub.start()
        page = PageWs()
        page.browser = "Firefox"  # type: ignore[attr-defined]
        thread = serve(hub, page)
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(m.get("type") == "alive" for m in page.sent):
            time.sleep(0.01)
        assert any(m.get("type") == "alive" for m in page.sent)
        page.push(None)
        thread.join(5)
        hub.close()
    messages = [r.getMessage() for r in caplog.records]
    assert "page connected (Firefox) (1 open)" in messages
    assert any(m.startswith("page disconnected after") and m.endswith("(0 open)") for m in messages)
    assert _browser("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0") == "Firefox"
    assert _browser("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36 Edg/131.0") == "Edge"
    assert _browser("Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 Chrome/131.0 Safari/537.36") == "Chrome"
    assert _browser("curl/8.0") == "other"
