# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Acceptance scenarios over the real modules, without models, devices or the installer (requirements
section 11; architecture section 9, stages 3 and 4).

Each test follows one scenario as far as it runs without a microphone, speakers, LM Studio or a download;
``docs/acceptance.md`` lists what remains for a live run.
"""

import http.client
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from test_app_wiring import NoOtherAudio, wait_for
from test_history import record
from test_ui import Client
from voice_loop import FakePlayer, FakeSynth

from tamakamo.app.wiring import App, AppOptions
from tamakamo.core.paths import AppPaths

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Running:
    app: App

    def call(self, method: str, path: str, body: Any = None, confirm: str | None = None) -> tuple[int, Any]:
        ui = self.app.ui
        assert ui is not None
        conn = http.client.HTTPConnection("127.0.0.1", ui.port, timeout=15)
        headers = {"X-Tamakamo-Token": ui.token, "Content-Type": "application/json"}
        if confirm:
            headers["X-Tamakamo-Confirm"] = confirm
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        if response.getheader("Content-Type", "").startswith("application/json"):
            return response.status, json.loads(raw)
        return response.status, raw.decode("utf-8")

    def get(self, path: str) -> Any:
        status, body = self.call("GET", path)
        assert status == 200, body
        return body

    def confirmed(self, method: str, path: str, body: Any = None) -> tuple[str, Any]:
        """A two-step operation (SEC-4): the effect first, then the confirmed call."""
        status, first = self.call(method, path, body)
        assert status == 409 and first["confirm"], first
        status, done = self.call(method, path, body, confirm=first["confirm"])
        assert status == 200, done
        return first["effect"], done

    def socket(self) -> Client:
        ui = self.app.ui
        assert ui is not None
        client = Client(ui.port, f"tamakamo, token.{ui.token}", origin=f"http://127.0.0.1:{ui.port}")
        assert client.status == 101
        return client


def start_app(folder: Path) -> App:
    paths = AppPaths(ROOT, folder / "settings", folder / "local")
    app = App(AppOptions(paths, catalog_file=folder / "none.json", models_dir=folder / "models", ui=True, ui_port=0,
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    return app


@pytest.fixture
def running(tmp_path: Path) -> Iterator[Running]:
    app = start_app(tmp_path)
    try:
        yield Running(app)
    finally:
        app.stop()


def ask(running: Running, command_id: str, text: str) -> dict[str, Any]:
    before = len(running.get("/api/history?limit=200")["entries"])
    status, body = running.call("POST", "/api/text", {"command_id": command_id, "text": text})
    assert status == 200, body
    wait_for(lambda: len(running.get("/api/history?limit=200")["entries"]) > before)
    entry_id = running.get("/api/history?limit=200")["entries"][-1]["id"]

    def closed() -> dict[str, Any] | None:
        entry = next(e for e in running.get("/api/history?limit=200")["entries"] if e["id"] == entry_id)
        return entry if entry["status"] not in ("running", None) else None

    wait_for(lambda: closed() is not None)
    return closed()  # type: ignore[return-value]


# --- AC-13: history on the main screen ------------------------------------------------------------------


def test_ac13_history_chat_copy_delete_new_dialogue_restart_and_clear(tmp_path: Path) -> None:
    app = start_app(tmp_path)
    running = Running(app)
    try:
        first = ask(running, "echo", "hello there")
        assert first["title"] == "Echo" and first["command_id"] == "echo" and first["data"] == "hello there"
        assert first["t"] and first["t_answer"] and first["source"] == "text"
        # without a voice model the echo cannot speak: the exchange closes as not_ready (CMD-7)
        assert first["status"] == "error" and first["error"] == "not_ready"
        second = ask(running, "echo", "second message")
        assert running.get("/api/history/search?q=second")["entries"][0]["id"] == second["id"]
        effect, _ = running.confirmed("DELETE", f"/api/history/{second['id']}")  # deleting asks first
        assert effect and [e["id"] for e in running.get("/api/history")["entries"]] == [first["id"]]
        # a spoken answer, as the voice loop records it (no voice model here)
        answered = record(app.history, "r-voice", "2026-12-11T01:09:59Z", command_id="question",  # type: ignore[arg-type]
                          title="Question", answer="Paris. It is the capital.")
        assert app.history.explain_source(None).id == answered  # "explain more" would continue it
    finally:
        app.stop()
    app = start_app(tmp_path)  # a restart keeps the history and what "explain more" continues
    running = Running(app)
    try:
        assert {e["id"] for e in running.get("/api/history")["entries"]} == {first["id"], answered}
        assert app.history.explain_source(None).id == answered
        assert running.call("POST", "/api/history/new_dialog", {})[0] == 200
        assert running.get("/api/history")["boundaries"]
        assert app.history.explain_source(None) is None  # HIS-8: after "New dialogue" no_previous
        export = running.call("POST", "/api/history/export", {"ids": [first["id"], answered]})[1]
        assert "hello there" in export and "Paris. It is the capital." in export  # a text file of the chosen records
        running.confirmed("POST", "/api/history/clear", {})
        assert running.get("/api/history")["entries"] == []
    finally:
        app.stop()


# --- AC-18: interface language without restart -----------------------------------------------------------


def test_ac18_the_interface_switches_language_without_restart(running: Running) -> None:
    client = running.socket()
    try:
        assert running.call("PUT", "/api/general", {"language": "ru"})[1] == {"language": "ru"}
        assert client.until("language")["language"] == "ru"  # open pages reload their strings
        assert running.get("/api/locales")["strings"]["ui.nav.settings"] == "Настройки"
        wait_for(lambda: {"id": "echo", "title": "Эхо"} in running.get("/api/commands/list")["commands"])  # unedited titles follow
        question = next(c["record"] for c in running.get("/api/commands")["commands"] if c["record"]["id"] == "question")
        assert running.call("POST", "/api/commands/save", {"record": dict(question, title="Мой вопрос"), "original_id": "question"})[1]["ok"]
        assert running.call("PUT", "/api/general", {"language": "en"})[0] == 200
        assert client.until("language")["language"] == "en"
        wait_for(lambda: {"id": "echo", "title": "Echo"} in running.get("/api/commands/list")["commands"])
        assert {"id": "question", "title": "Мой вопрос"} in running.get("/api/commands/list")["commands"]  # the user's title stays
        assert running.get("/api/locales")["strings"]["ui.nav.settings"] == "Settings"
        assert running.call("PUT", "/api/general", {"language": "de"})[0] == 400  # no German interface in v1
    finally:
        client.close()


# --- AC-2: a new data language through the Translate wizard ----------------------------------------------


def test_ac2_translate_wizard_adds_a_german_command(running: Running) -> None:
    """Without the download and the voice test: the phrases come from the templates, pass the phrase check
    and the command answers a text test; it is not ready until a language model is configured."""
    drafts = running.call("POST", "/api/commands/translate/drafts", {"from": "de", "to": "en", "reverse": True, "explain": False})[1]["drafts"]
    records = [d["record"] for d in drafts]
    assert [r["phrases"]["en"] for r in records] == [["translate from german"], ["translate into german"]]
    assert all(d["errors"] == [] for d in drafts)
    for record in records:
        status, body = running.call("POST", "/api/commands/save", {"record": record, "original_id": None})
        assert status == 200 and body["ok"], body
    listing = running.get("/api/commands")
    saved = {c["record"]["id"]: c for c in listing["commands"]}
    assert saved["translate_de_en"]["record"]["data"] == {"language": "de", "mode": "required"}
    assert saved["translate_de_en"]["ready"] is not None  # no LLM provider here: not ready (CMD-7)
    match = running.call("POST", "/api/commands/test/text", {"text": "translate from german"})[1]
    assert match["command_id"] == "translate_de_en" and match["exact"] is True


# --- AC-3: a registered script gets the data literally; a hung one ends at its time limit ----------------


def register(running: Running, title: str, path: Path, **fields: Any) -> str:
    script = {"title": title, "path": str(path), "args": [], "timeout_s": 10, "data_via": "stdin", "output": "ignore", **fields}
    status, first = running.call("POST", "/api/scripts/save", {"script": script})
    assert status == 409 and str(path) in first["effect"], first  # the full command line is shown first
    status, done = running.call("POST", "/api/scripts/save", {"script": script}, confirm=first["confirm"])
    assert status == 200, done
    return next(s["id"] for s in done["scripts"] if s["title"] == title)


def script_command(running: Running, title: str, script_id: str, **params: Any) -> str:
    record = {"title": title, "enabled": True, "phrases": {"en": [title.lower()]}, "data": {"mode": "optional", "language": "@primary"},
              "action": {"type": "script.run", "params": {"script": script_id, **params}}, "output": {"speak": False, "show": True}}  # fmt: skip
    status, body = running.call("POST", "/api/commands/save", {"record": record, "original_id": None})
    assert status == 200 and body["ok"], body
    return str(body["command_id"])


def readiness(running: Running, command_id: str) -> str | None:
    return next(c["ready"] for c in running.get("/api/commands")["commands"] if c["record"]["id"] == command_id)


def test_ac3_a_registered_script_gets_the_data_literally_and_a_hung_one_is_ended(running: Running, tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    out = tools / "received.txt"
    writer = tools / "write note.py"
    writer.write_text("import sys, pathlib\npathlib.Path(sys.argv[0]).with_name('received.txt').write_text(sys.stdin.read(), encoding='utf-8')\n",
                      encoding="utf-8")  # fmt: skip
    note = script_command(running, "Write note", register(running, "Write note", writer))
    assert readiness(running, note) is None
    data = 'say "hi" & echo pwned; $(rm -rf) %PATH% `id`'
    entry = ask(running, note, data)
    assert entry["status"] == "done" and out.read_text(encoding="utf-8") == data  # CMD-12: literally, on standard input

    hung = tools / "hang.py"
    hung.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    slow = script_command(running, "Hang", register(running, "Hang", hung, timeout_s=1))
    started = time.monotonic()
    entry = ask(running, slow, "")
    assert entry["status"] == "error" and entry["error"] == "script_timeout" and time.monotonic() - started < 15

    writer.write_text(writer.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    assert readiness(running, note) == "script_changed"  # CMD-15: waits for a new confirmation
    assert ask(running, note, "again")["error"] == "not_ready" and out.read_text(encoding="utf-8") == data
    status, body = running.call("POST", "/api/scripts/write_note/confirm", {})
    running.call("POST", "/api/scripts/write_note/confirm", {}, confirm=body["confirm"])
    assert readiness(running, note) is None
    assert ask(running, note, "again")["status"] == "done" and out.read_text(encoding="utf-8") == "again"
    running.confirmed("DELETE", "/api/scripts/write_note")
    assert readiness(running, note) == "no_script"


# --- AC-10: command language Russian -> German ------------------------------------------------------------


def test_ac10_built_ins_take_the_shipped_german_phrases_and_own_commands_wait_for_theirs(running: Running) -> None:
    app = running.app
    assert app.settings.update({"languages.command": "ru"}) == []
    wait_for(lambda: "ru" in app.commands_file.current.get("echo").phrases)
    own = {"title": "Weather", "phrases": {"ru": ["погода"]}, "data": {"mode": "required", "language": "@primary"},
           "action": {"type": "core.echo", "params": {}}}  # fmt: skip
    assert running.call("POST", "/api/commands/save", {"record": own, "original_id": None})[1]["ok"]
    assert app.settings.update({"languages.command": "de"}) == []
    wait_for(lambda: "de" in app.commands_file.current.get("echo").phrases)
    current = app.commands_file.current
    assert current.get("echo").phrases["de"] == ("echo", "mikrofon test")
    assert current.get("stop").phrases["de"] == ("stopp", "halt", "abbrechen")
    assert current.get("echo").phrases["ru"]  # the Russian phrases stay for a switch back
    listing = running.get("/api/commands")
    assert listing["language"] == "de" and listing["builtin_set"] is True
    ready = {c["record"]["id"]: c["ready"] for c in listing["commands"]}
    assert ready["weather"] == "no_phrases"  # not ready until German phrases are added (CMD-7)
    own_record = next(c["record"] for c in listing["commands"] if c["record"]["id"] == "weather")
    own_record["phrases"]["de"] = ["wetter"]
    assert running.call("POST", "/api/commands/save", {"record": own_record, "original_id": "weather"})[1]["ok"]
    ready = {c["record"]["id"]: c["ready"] for c in running.get("/api/commands")["commands"]}
    assert ready["weather"] != "no_phrases"
    drafts = running.call("POST", "/api/commands/translate/drafts", {"from": "it", "to": "de", "reverse": True, "explain": False})[1]["drafts"]
    assert [d["record"]["phrases"]["de"] for d in drafts] == [["übersetze aus dem italienischen"], ["übersetze ins italienische"]]


# --- a missing voice is named before and after saving (CMD-7, LNG-6) -------------------------------------


def test_a_command_without_a_voice_says_which_one_is_missing(running: Running) -> None:
    """2026-12-11: a command answering in Russian without a Russian voice was "not ready" with no hint
    which part was missing; no voice is installed in this test app."""
    record = {"title": "Echo in Russian", "phrases": {"en": ["russian parrot"]}, "data": {"mode": "required", "language": "@primary"},
              "action": {"type": "core.echo", "params": {}}, "output": {"language": "ru"}}  # fmt: skip
    assert running.call("POST", "/api/commands/check", {"record": record})[1]["ready"] == "no_voice:ru"
    saved = running.call("POST", "/api/commands/save", {"record": record, "original_id": None})[1]
    assert saved["ok"] and saved["ready"] == "no_voice:ru"
    ready = {c["record"]["id"]: c["ready"] for c in running.get("/api/commands")["commands"]}
    assert ready["echo_in_russian"] == "no_voice:ru" and ready["echo"] == "no_voice:en"
    drafts = running.call("POST", "/api/commands/translate/drafts", {"from": "it", "to": "en", "reverse": False, "explain": False})[1]
    assert drafts["drafts"][0]["ready"] == "no_provider"  # the language model comes first


def test_the_app_assigns_an_installed_voice_to_an_output_language_without_one(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from test_ui_catalog import info

    from tamakamo.app import wiring

    class Admin:
        def __init__(self, components: object) -> None:
            pass

        def components(self) -> list:  # type: ignore[type-arg]
            return [info("piper-en", "voice", ("en",), state="installed"), info("piper-ru", "voice", ("ru",), state="installed")]

    class Settings:
        data = {"languages.output": ["ru", "en"], "output.voices": {"en": "piper-en"}}

        def get(self, key: str, default: Any = None) -> Any:
            return self.data.get(key, default)

        def update(self, changes: dict[str, Any]) -> list[Any]:
            self.data.update(changes)
            return []

    monkeypatch.setattr(wiring, "ComponentsAdminService", Admin)
    app = App.__new__(App)
    app.settings = Settings()  # type: ignore[assignment]
    app.components = None  # type: ignore[assignment]
    app._assign_voices()
    assert app.settings.data["output.voices"] == {"en": "piper-en", "ru": "piper-ru"}  # type: ignore[attr-defined]

