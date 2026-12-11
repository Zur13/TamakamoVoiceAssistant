# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The script registry on the Commands page (CMD-11 ... CMD-15, SEC-4): validation, the full command line
and checksum shown for confirmation, writing ``scripts.yaml``, confirming a changed file again, removal."""

import http.client
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tamakamo.commands.scripts import ScriptRegistry, ScriptsFile, checksum_state, file_sha256
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.files import load_yaml_file
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_ui import FakeSettings

PY = "C:\\Python\\python.exe"


@dataclass
class FakeRunner:
    running: set[str] = field(default_factory=set)

    def is_running(self, script_id: str) -> bool:
        return script_id in self.running


@dataclass
class Registry:
    admin: ScriptRegistry
    file: ScriptsFile
    folder: Path
    runner: FakeRunner
    users: list[tuple[str, str]]
    changes: list[int]

    def script(self, name: str = "note.py", text: str = "print('hi')\n") -> Path:
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    file = ScriptsFile(tmp_path / "scripts.yaml")
    file.load()
    runner, users, changes = FakeRunner(), [], []
    admin = ScriptRegistry(file, runner, commands=lambda: list(users), python=PY,  # type: ignore[arg-type]
                           now=lambda: datetime(2026, 12, 11, 2, 0, 0), changed=lambda: changes.append(1))  # fmt: skip
    folder = tmp_path / "tools"
    folder.mkdir()
    return Registry(admin, file, folder, runner, users, changes)


def draft(file: Path | str, **changes: Any) -> dict[str, Any]:
    record = {"title": "Add a note", "path": str(file), "args": ["--quiet"], "timeout_s": 20, "data_via": "stdin", "output": "say"}
    record.update(changes)
    return record


def test_a_registration_shows_the_command_line_and_checksum_before_anything_is_written(registry: Registry) -> None:
    path = registry.script()
    prepared = registry.admin.prepare(draft(path), None)
    assert prepared.errors == ()
    assert prepared.command_line == (PY, "-X", "utf8", str(path), "--quiet")  # CMD-11: interpreter by extension
    assert prepared.sha256 == file_sha256(path) and prepared.record["id"] == "add_a_note"
    assert not (registry.folder.parent / "scripts.yaml").exists()  # nothing yet
    assert registry.admin.save(prepared, None) == ()
    saved = load_yaml_file(registry.folder.parent / "scripts.yaml").data["scripts"][0]
    assert saved["argv"] == [str(path), "--quiet"] and saved["confirmed"] == {"at": "2026-12-11T02:00:00", "sha256": prepared.sha256}
    assert registry.file.get("add_a_note") is not None and registry.changes == [1]
    info = registry.admin.listing()[0]
    assert info.state is None and info.command_line[0] == PY and info.used_by == () and not info.running


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.ps1", ("powershell.exe", "-NoProfile", "-File")), ("a.cmd", ("cmd.exe", "/d", "/c")),
     ("a.bat", ("cmd.exe", "/d", "/c")), ("a.exe", ())],
)  # fmt: skip
def test_interpreters_by_extension(registry: Registry, name: str, expected: tuple[str, ...]) -> None:
    path = registry.script(name, "x")
    line = registry.admin.prepare(draft(path, args=[]), None).command_line
    assert line == (*expected, str(path))  # the execution policy is not bypassed (no -ExecutionPolicy)


@pytest.mark.parametrize(
    ("changes", "error"),
    [({"title": " "}, "title"), ({"path": "note.py"}, "path_absolute"), ({"path": "C:\\nowhere\\x.py"}, "path_missing"),
     ({"timeout_s": 0}, "timeout_s"), ({"timeout_s": True}, "timeout_s"), ({"data_via": "argv"}, "data_via"),
     ({"output": "shout"}, "output"), ({"args": "a b"}, "args"), ({"cwd": "relative"}, "cwd"),
     ({"output_language": "English"}, "output_language")],
)  # fmt: skip
def test_invalid_registrations_are_refused(registry: Registry, changes: dict[str, Any], error: str) -> None:
    path = registry.script()
    prepared = registry.admin.prepare(draft(path, **changes), None)
    assert error in prepared.errors and registry.admin.save(prepared, None) == prepared.errors


def test_other_file_types_cannot_be_registered(registry: Registry) -> None:
    assert registry.admin.prepare(draft(registry.script("run.js", "x")), None).errors == ("path_type",)


def test_a_file_changed_while_confirming_is_refused(registry: Registry) -> None:
    path = registry.script()
    prepared = registry.admin.prepare(draft(path), None)
    path.write_text("print('changed')\n", encoding="utf-8")
    assert registry.admin.save(prepared, None) == ("file_changed",) and registry.file.all() == []


def test_a_changed_file_needs_confirmation_again(registry: Registry) -> None:
    """CMD-15."""
    path = registry.script()
    registry.admin.save(registry.admin.prepare(draft(path), None), None)
    path.write_text("print('edited')\n", encoding="utf-8")
    assert registry.admin.listing()[0].state == "changed" and checksum_state(registry.file.get("add_a_note")) == "changed"  # type: ignore[arg-type]
    again = registry.admin.prepare(draft(path), "add_a_note")
    assert again.record["id"] == "add_a_note" and registry.admin.save(again, "add_a_note") == ()
    assert registry.admin.listing()[0].state is None and len(registry.file.all()) == 1
    path.unlink()
    assert registry.admin.listing()[0].state == "missing"


def test_ids_stay_unique_and_removal(registry: Registry) -> None:
    path = registry.script()
    registry.admin.save(registry.admin.prepare(draft(path), None), None)
    registry.admin.save(registry.admin.prepare(draft(path, args=[]), None), None)
    assert [s.id for s in registry.admin.listing()] == ["add_a_note", "add_a_note_2"]
    registry.users.append(("note", "add_a_note"))
    registry.runner.running.add("add_a_note")
    first = registry.admin.listing()[0]
    assert first.used_by == ("note",) and first.running
    assert registry.admin.delete("add_a_note") and [s.id for s in registry.admin.listing()] == ["add_a_note_2"]
    assert not registry.admin.delete("add_a_note")
    assert registry.admin.prepare(draft(path), "gone").errors == ("no_script",)


# --- the page API (SEC-4) ---------------------------------------------------------------------------


@dataclass
class Http:
    server: UiServer
    registry: Registry

    def call(self, method: str, path: str, body: Any = None, confirm: str | None = None) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        headers = {"X-Tamakamo-Token": self.server.token, "Content-Type": "application/json"}
        if confirm:
            headers["X-Tamakamo-Confirm"] = confirm
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        return response.status, data


@pytest.fixture
def page(registry: Registry) -> Iterator[Http]:
    bus = EventBus(SessionClock())
    texts = {
        "confirm.script_register": "Register {title}: {command_line} ({data_via}) {sha256}",
        "confirm.script_changed": "Changed {title}: {command_line} {sha256}",
        "confirm.script_delete": "Remove {title}?", "confirm.script_delete_used": "Remove {title}? Used by {commands}",
        "ui.scripts.data_via.stdin": "on standard input", "ui.scripts.data_via.env": "in TAMAKAMO_DATA",
    }  # fmt: skip
    settings = FakeSettings()
    backends = UiBackends(bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
                          strings=lambda lang: texts, text=lambda key, lang: texts.get(key, key), app_state=lambda: "idle",
                          missing=lambda: [], scripts_admin=registry.admin)  # fmt: skip
    api = UiApi(backends)
    server = UiServer(all_routes(api), PageHub(bus, api).serve, port=0)
    server.start()
    try:
        yield Http(server, registry)
    finally:
        server.stop()
        bus.close()


def test_registration_over_the_page_takes_two_steps(page: Http) -> None:
    path = page.registry.script("tool with space.py")
    assert page.call("GET", "/api/scripts")[1] == {"scripts": [], "types": [".ps1", ".cmd", ".bat", ".py", ".exe"]}
    assert page.call("POST", "/api/scripts/save", {"script": draft("relative.py")})[1] == {"errors": ["path_absolute"]}
    status, body = page.call("POST", "/api/scripts/save", {"script": draft(path)})
    assert status == 409 and body["command_line"] == [PY, "-X", "utf8", str(path), "--quiet"]
    assert body["effect"] == f'Register Add a note: {PY} -X utf8 "{path}" --quiet (on standard input) {file_sha256(path)[:16]}'
    assert page.registry.file.all() == []  # SEC-4: nothing before the confirmation
    status, done = page.call("POST", "/api/scripts/save", {"script": draft(path)}, confirm=body["confirm"])
    assert status == 200 and done["scripts"][0]["id"] == "add_a_note" and done["scripts"][0]["state"] is None
    # a confirmation is used once and is bound to the file it showed
    status, again = page.call("POST", "/api/scripts/save", {"script": draft(path), "original_id": "add_a_note"})
    path.write_text("print('swapped')\n", encoding="utf-8")
    status, swapped = page.call("POST", "/api/scripts/save", {"script": draft(path), "original_id": "add_a_note"}, confirm=again["confirm"])
    assert status == 409 and swapped["confirm"] != again["confirm"]  # asked again: the checksum differs
    assert page.registry.file.get("add_a_note").confirmed_sha256 != file_sha256(path)  # type: ignore[union-attr]


def test_confirming_a_changed_file_again_and_removing(page: Http) -> None:
    path = page.registry.script()
    first = page.call("POST", "/api/scripts/save", {"script": draft(path)})[1]
    page.call("POST", "/api/scripts/save", {"script": draft(path)}, confirm=first["confirm"])
    path.write_text("print('edited')\n", encoding="utf-8")
    assert page.call("GET", "/api/scripts")[1]["scripts"][0]["state"] == "changed"
    status, body = page.call("POST", "/api/scripts/add_a_note/confirm", {})
    assert status == 409 and body["effect"].startswith("Changed Add a note:") and file_sha256(path)[:16] in body["effect"]
    done = page.call("POST", "/api/scripts/add_a_note/confirm", {}, confirm=body["confirm"])[1]
    assert done["scripts"][0]["state"] is None
    assert page.call("POST", "/api/scripts/nothing/confirm", {})[0] == 404
    page.registry.users.append(("note", "add_a_note"))
    status, body = page.call("DELETE", "/api/scripts/add_a_note")
    assert status == 409 and body["effect"] == "Remove Add a note? Used by note"
    assert page.call("DELETE", "/api/scripts/add_a_note", confirm=body["confirm"])[1]["scripts"] == []
    assert page.call("DELETE", "/api/scripts/add_a_note")[0] == 404

