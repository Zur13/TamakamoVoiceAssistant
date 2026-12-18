# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The composition root without models or devices (FRS-12, CMD-7, RUN-1)."""

import json
import time
from pathlib import Path

from tamakamo.app.wiring import App, AppOptions
from tamakamo.contracts.events import PlatformCommand
from tamakamo.core.paths import AppPaths
from voice_loop import FakePlayer, FakeSynth

ROOT = Path(__file__).resolve().parents[1]


class NoOtherAudio:
    """Never touches the user's real audio sessions during tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def lower(self, mode, duck_level, app_device) -> None:  # type: ignore[no-untyped-def]
        self.calls.append(f"lower:{mode}")

    def restore(self) -> None:
        self.calls.append("restore")

    def recover(self) -> None:
        self.calls.append("recover")

    def last_error(self) -> None:
        return None


def wait_for(predicate, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    while time.monotonic() < end and not predicate():
        time.sleep(0.02)
    assert predicate()


def test_without_the_minimum_the_app_is_not_configured_and_text_still_works(tmp_path: Path) -> None:
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert app.voice is None
        assert app.app_state.current() == "not_configured"
        assert paths.settings_file.is_file() and paths.commands_file.is_file()  # created with the built-ins
        rid = app.text.submit("echo", "hello", "en")  # type: ignore[union-attr]
        log = paths.logs_dir / "tamakamo.jsonl"

        def responses() -> list[dict]:
            if not log.exists():
                return []
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            return [r for r in rows if r["kind"] == "result.say" and r.get("request_id") == rid]

        wait_for(lambda: bool(responses()))
        assert responses()[0]["standard"] == "not_ready"  # no voice installed for English (CMD-7)
        app.bus.publish(PlatformCommand("stop", "key"))
        app.bus.flush()
    finally:
        app.stop()


def test_a_broken_commands_file_is_reported_and_the_builtins_answer(tmp_path: Path) -> None:
    """CMD-2: a file that is not a command file (here a pasted shell line) never leaves the app without
    commands; the error, with its line, is in the log and in ``file_errors`` (the console prints it)."""
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    paths.settings_dir.mkdir(parents=True)
    paths.commands_file.write_text("New-Item -Force x | Out-Null; Set-Content y @'\nversion: 1\n'@\n", encoding="utf-8")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        errors = [str(e) for e in app.file_errors()]
        assert errors and errors[0].startswith("commands.yaml, line ")
        assert [c.id for c in app.commands_file.current.commands] == ["echo", "question", "repeat", "explain", "stop"]
        assert paths.commands_file.read_text(encoding="utf-8").startswith("New-Item")  # left for the user
        app.bus.flush()
        rows = [json.loads(line) for line in (paths.logs_dir / "tamakamo.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any("commands file invalid" in r.get("message", "") for r in rows)
    finally:
        app.stop()


def test_the_pages_show_the_app_and_the_tray_opens_them(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D5, RUN-12, FRS-12: the main screen's API over the real modules; "open_main" opens the address
    with the session token in the fragment (the browser is not started in the test)."""
    import http.client

    from tamakamo.app import wiring

    opened: list[str] = []
    monkeypatch.setattr(wiring, "open_uri", lambda uri: opened.append(uri) or True)
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models", ui=True, ui_port=0,
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert app.ui is not None

        def call(method: str, path: str, body: dict | None = None) -> dict:
            conn = http.client.HTTPConnection("127.0.0.1", app.ui.port, timeout=10)  # type: ignore[union-attr]
            headers = {"X-Tamakamo-Token": app.ui.token, "Content-Type": "application/json"}  # type: ignore[union-attr]
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            response = conn.getresponse()
            data = json.loads(response.read())
            conn.close()
            return data

        state = call("GET", "/api/state")
        assert state["state"] == "not_configured" and state["configured"] is False
        assert state["missing"] == ["vad", "command_recognizer", "wake_kws"]
        assert {"id": "echo", "title": "Echo"} in call("GET", "/api/commands/list")["commands"]
        assert call("GET", "/api/locales?language=ru")["strings"]["ui.nav.settings"] == "Настройки"
        call("POST", "/api/text", {"command_id": "echo", "text": "hello"})
        wait_for(lambda: bool(call("GET", "/api/history")["entries"]))
        entry = call("GET", "/api/history")["entries"][0]
        assert entry["title"] == "Echo" and entry["data"] == "hello" and entry["source"] == "text"
        app.bus.publish(PlatformCommand("open_main", "tray"))
        app.bus.publish(PlatformCommand("open_settings", "tray"))
        wait_for(lambda: len(opened) == 2)
        assert opened == [app.ui.url("/"), app.ui.url("/settings")]
        assert opened[0].endswith("/#token=" + app.ui.token)
    finally:
        app.stop()
    assert app.exited.is_set()


def test_settings_pages_over_the_real_modules(tmp_path: Path) -> None:
    """NFR-6, AC-13: the diagnostic package holds no request or history text; the History page's limit
    reaches the history store through the settings; System check and About answer."""
    import http.client
    import io
    import zipfile

    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models", ui=True, ui_port=0,
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert app.ui is not None

        def call(method: str, path: str, body: dict | None = None, confirm: str | None = None) -> tuple[int, bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", app.ui.port, timeout=30)  # type: ignore[union-attr]
            headers = {"X-Tamakamo-Token": app.ui.token, "Content-Type": "application/json"}  # type: ignore[union-attr]
            if confirm:
                headers["X-Tamakamo-Confirm"] = confirm
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            response = conn.getresponse()
            data = response.read()
            conn.close()
            return response.status, data

        for text in ("secret words one", "secret words two"):
            call("POST", "/api/text", {"command_id": "echo", "text": text})
        wait_for(lambda: len(json.loads(call("GET", "/api/history")[1])["entries"]) == 2)
        status, data = call("POST", "/api/diagnostics/export", {})
        assert status == 200
        archive = zipfile.ZipFile(io.BytesIO(data))
        assert {"versions.json", "components.json", "system.json"} <= set(archive.namelist())
        assert any(name.startswith("log/") for name in archive.namelist())
        assert all(b"secret words" not in archive.read(name) for name in archive.namelist())
        system = json.loads(call("GET", "/api/system")[1])
        ids = [item["id"] for item in system["items"]]
        assert {"windows", "cpu", "ram", "disk", "llm", "microphone"} <= set(ids)
        about = json.loads(call("GET", "/api/about")[1])
        assert about["app"]["licence"] == "GPL-3.0-or-later" and "Redistribution and use" in about["speexdsp"]
        assert any(lib["name"].lower() == "piper-tts" for lib in about["libraries"])
        assert json.loads(call("GET", "/api/hotkeys")[1])["available"] is False  # hotkeys=False in this run
        status, data = call("PUT", "/api/history/settings", {"enabled": True, "save_to_disk": True, "max_entries": 1})
        assert status == 409
        confirm = json.loads(data)["confirm"]
        assert call("PUT", "/api/history/settings", {"enabled": True, "save_to_disk": True, "max_entries": 1}, confirm)[0] == 200
        wait_for(lambda: len(json.loads(call("GET", "/api/history")[1])["entries"]) == 1)
        assert app.settings.get("history.max_entries") == 1
    finally:
        app.stop()


def test_responses_and_cues_over_the_real_modules(tmp_path: Path) -> None:
    """RSP-3: an uploaded WAV becomes a cue choice, plays through the app's player at the cue volume,
    and an edited response lands in the user's responses.yaml."""
    import base64
    import http.client
    import wave as wave_module

    import numpy as np

    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    player = FakePlayer(FakeSynth())
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models", ui=True, ui_port=0,
                         player=player, other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", app.ui.port, timeout=30)  # type: ignore[union-attr]
            headers = {"X-Tamakamo-Token": app.ui.token, "Content-Type": "application/json"}  # type: ignore[union-attr]
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            response = conn.getresponse()
            data = json.loads(response.read())
            conn.close()
            return response.status, data

        wav = tmp_path / "bell.wav"
        with wave_module.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.sin(np.arange(4000) / 5.0) * 20000).astype("<i2").tobytes())
        status, body = call("POST", "/api/cues/sounds", {"name": "My Bell.wav", "data": base64.b64encode(wav.read_bytes()).decode()})
        assert status == 200 and body["saved"] == "My-Bell.wav" and (paths.user_sounds_dir / "My-Bell.wav").is_file()
        assert call("PUT", "/api/cues/listening", {"sound": "My-Bell.wav"})[0] == 200
        sizes: list[int] = []
        original = player.play
        player.play = lambda samples, rate, on_start: sizes.append(samples.size) or original(samples, rate, on_start)  # type: ignore[method-assign]
        call("POST", "/api/cues/listening/preview", {})
        wait_for(lambda: bool(sizes))
        assert sizes == [4000]  # the user's sound (0.25 s at 16 kHz), not a shipped cue
        assert call("PUT", "/api/responses/en/busy", {"text": "Still busy"})[0] == 200
        assert "Still busy" in paths.user_responses_file.read_text(encoding="utf-8")
        assert app.responses.text("busy", "en") == "Still busy"
        body = call("GET", "/api/llm")[1]
        assert body["provider"] == "lmstudio" and body["status"]["state"] in ("available", "not_running", "not_found")
    finally:
        app.stop()


def test_a_new_command_language_rebuilds_listening_and_adds_builtin_phrases(tmp_path: Path, caplog) -> None:  # type: ignore[no-untyped-def]
    """LNG-9, section 6.7: the built-in commands get the shipped Russian phrases at once; listening is
    rebuilt (here still without models, so the app stays not configured)."""
    import logging

    from tamakamo.contracts.events import ComponentStateChanged

    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert "ru" not in app.commands_file.current.get("echo").phrases
        with caplog.at_level(logging.INFO, logger="tamakamo.app.wiring"):
            assert app.settings.update({"languages.command": "ru"}) == []
            wait_for(lambda: "ru" in app.commands_file.current.get("echo").phrases)
            wait_for(lambda: any("listening rebuilt (command language)" in r.getMessage() for r in caplog.records))
        assert app.commands_file.current.get("echo").phrases["en"]  # the English phrases stay
        assert app.voice is None and app.app_state.current() == "not_configured"
        app.bus.publish(ComponentStateChanged("vad-x", "installed"))  # not in this catalog: ignored
        assert app._input_timer is None
    finally:
        app.stop()


def test_the_app_switches_onnx_telemetry_off_at_start(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import sys
    from types import SimpleNamespace

    from tamakamo.app import wiring

    calls: list[str] = []
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(disable_telemetry_events=lambda: calls.append("off")))
    wiring._disable_onnx_telemetry()
    assert calls == ["off"]
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # not importable: a warning, never an error
    wiring._disable_onnx_telemetry()
    monkeypatch.setattr(wiring, "_disable_onnx_telemetry", lambda: calls.append("at start"))
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    app.stop()
    assert calls == ["off", "at start"]



def test_a_listening_engine_that_fails_at_start_leaves_the_app_running(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def fail(self: App) -> None:
        raise RuntimeError("model refused")

    monkeypatch.setattr(App, "_start_input", fail)
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert app.voice is None and app.app_state.current() == "not_configured"
    finally:
        app.stop()


def test_an_empty_installation_is_recognised_for_the_wizard(tmp_path: Path) -> None:
    installed: list[str] = []
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths))
    app.models = lambda kind, language: [tmp_path] if kind in installed else []
    assert app.no_models_installed()
    installed.append("voice")
    assert not app.no_models_installed()


def test_built_in_titles_follow_the_interface_language_at_start(tmp_path: Path) -> None:
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    options = AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False)  # fmt: skip

    def titles() -> dict[str, str]:
        app = App(options)
        app.start()
        try:
            return {command.id: command.title for command in app.commands_file.current.commands}
        finally:
            app.stop()

    assert titles()["echo"] == "Echo"
    paths.settings_file.write_text("version: 1\nui:\n  language: ru\n", encoding="utf-8")
    assert titles()["echo"] == "Эхо"
    paths.commands_file.write_text(paths.commands_file.read_text(encoding="utf-8").replace("title: Эхо", "title: My echo"),
                                   encoding="utf-8")  # fmt: skip
    assert titles()["echo"] == "My echo"  # a title the user chose stays


def test_echo_cancellation_switches_with_the_output_device(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from tamakamo.app import wiring

    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        device = SimpleNamespace(name="Speakers")
        app.player = SimpleNamespace(device=lambda: device)  # type: ignore[assignment]
        forms = {"Speakers": "speakers", "Earbuds": "headphones"}
        monkeypatch.setattr(app.audio_host, "output_form", lambda name: forms[name])
        monkeypatch.setattr(wiring.speex, "create", lambda library: "canceller")
        switched: list[object] = []
        app._echo = SimpleNamespace(set_canceller=switched.append)  # type: ignore[assignment]
        app._apply_echo()
        device.name = "Earbuds"  # connected: Windows made them the default
        app._apply_echo()
        app._apply_echo()  # nothing changed: nothing is rebuilt
        assert switched == ["canceller", None]
        app.settings.update({"audio.echo_devices": {"Earbuds": "on"}})
        wait_for(lambda: switched == ["canceller", None, "canceller"])
        device.name = "Speakers"
        app._apply_echo()
        assert app.echo_device()["on"] and len(switched) == 3
    finally:
        app._echo = None
        app.stop()

