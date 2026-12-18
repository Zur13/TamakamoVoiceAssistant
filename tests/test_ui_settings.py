# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings pages API: Wake phrase, Audio, Hotkeys, History, Log, System check, About
(FRS-2, FRS-3, FRS-7, FRS-15, HIS-9, NFR-6, REL-5, SEC-4, SEC-7)."""

import http.client
import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from tamakamo.contracts.input import EchoStatus, MicCheck, SampleTake, WakeCheck, WakeSample
from tamakamo.contracts.platform import AudioDeviceInfo
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_ui import FakeHistory, FakeInput, FakeOutput, FakeSettings


class SampleInput(FakeInput):
    def __init__(self) -> None:
        super().__init__()
        self.stored = [WakeSample("sample-1", "2026-12-10T10:00:00+01:00", 1.7)]
        self.next_take = SampleTake(WakeSample("sample-2", "2026-12-10T10:01:00+01:00", 1.6), None, 0.9, -24.0)
        self.next_check = MicCheck(None, 1.4, -26.0, -9.5)

    def samples(self) -> list[WakeSample]:
        return list(self.stored)

    def record_sample(self, timeout_s: float = 15.0) -> SampleTake:
        if self.next_take.sample is not None:
            self.stored.append(self.next_take.sample)
        return self.next_take

    def delete_sample(self, sample_id: str) -> bool:
        before = len(self.stored)
        self.stored = [s for s in self.stored if s.id != sample_id]
        return len(self.stored) < before

    def delete_samples(self) -> int:
        count, self.stored = len(self.stored), []
        return count

    def check_wake(self, seconds: float) -> WakeCheck:
        return WakeCheck(seconds, 3, {"dtw": 3, "sherpa_kws": 2})

    def check_microphone(self, timeout_s: float = 15.0) -> MicCheck:
        return self.next_check

    def echo_status(self) -> EchoStatus:
        return EchoStatus("speex", True, False, 12.5)

    def sample_audio(self, sample_id: str) -> Any:
        return [0.0] * 10 if sample_id == "sample-1" else None


@dataclass
class CueOutput(FakeOutput):
    cues: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__init__()

    def play_cue(self, name: str) -> None:
        self.cues.append(name)

    def play_audio(self, samples: Any, rate: int) -> None:
        self.cues.append(f"audio:{len(samples)}@{rate}")

    def preview_response(self, code: str, language: str) -> None:
        self.cues.append(f"preview:{code}:{language}")


class Hotkeys:
    def __init__(self) -> None:
        self.bound = {"stop": "Ctrl+Alt+S", "pause_listening": "Ctrl+Alt+M"}

    def binding(self, action: str) -> str | None:
        return self.bound.get(action)

    def bind(self, action: str, combination: str) -> str | None:
        if combination == "Ctrl+Alt+Del":
            return "taken"
        if "+" not in combination:
            return "invalid"
        self.bound[action] = combination
        return None


@dataclass
class Rig:
    server: UiServer
    settings: FakeSettings
    input: SampleInput
    output: CueOutput
    hotkeys: Hotkeys
    history: FakeHistory

    def call(self, method: str, path: str, body: Any = None, confirm: str | None = None) -> tuple[int, Any, http.client.HTTPResponse]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        headers = {"X-Tamakamo-Token": self.server.token, "Content-Type": "application/json"}
        if confirm:
            headers["X-Tamakamo-Confirm"] = confirm
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        kind = response.getheader("Content-Type") or ""
        return response.status, json.loads(raw) if kind.startswith("application/json") else raw, response


@pytest.fixture
def rig() -> Iterator[Rig]:
    bus = EventBus(SessionClock())
    settings, inp, out, hotkeys, history = FakeSettings(), SampleInput(), CueOutput(), Hotkeys(), FakeHistory()
    settings.data.update({"audio.input_device": "auto", "audio.output_device": "auto", "audio.echo_canceller": "speex",
                          "audio.other_apps.mode": "duck", "audio.other_apps.duck_level": 0.2, "wake.phrase": "Hey Tamakamo",
                          "hotkeys.stop": "Ctrl+Alt+S", "hotkeys.pause_listening": "Ctrl+Alt+M",
                          "history.enabled": True, "history.save_to_disk": True, "history.max_entries": 1000})  # fmt: skip
    strings = {"confirm.wake_delete_all": "Delete {count} samples?", "confirm.history_limit": "Delete {count} to keep {limit}?"}
    devices = [AudioDeviceInfo("Microphone (USB)", "input", True), AudioDeviceInfo("Headset (WH Hands-Free AG Audio)", "input", False),
               AudioDeviceInfo("Speakers (USB)", "output", True)]  # fmt: skip
    backends = UiBackends(
        bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
        strings=lambda lang: strings, text=lambda key, lang: strings.get(key, key), app_state=lambda: "idle",
        missing=lambda: [], input=inp, output=out, history=history,  # type: ignore[arg-type]
        audio_devices=lambda: devices, other_audio_error=lambda: "COMError",
        hotkey_binding=hotkeys.binding, bind_hotkey=hotkeys.bind,
        log_tail=lambda n: [{"t": 1.0, "kind": "log", "level": "INFO", "message": "x"}][:n],
        system_check=lambda: {"items": [{"id": "cpu", "status": "ok", "advice": None, "values": {"cores": 8}}], "gpu": None},
        diagnostics=lambda: ("diag.zip", _zip()), about=lambda: {"app": {"name": "Tamakamo"}},
    )  # fmt: skip
    api = UiApi(backends)
    hub = PageHub(bus, api)
    server = UiServer(all_routes(api), hub.serve, port=0)
    server.start()
    try:
        yield Rig(server, settings, inp, out, hotkeys, history)
    finally:
        server.stop()
        bus.close()


def _zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("versions.json", "{}")
    return buffer.getvalue()


# --- Wake phrase -----------------------------------------------------------------------------------


def test_wake_page_records_and_confirms_with_a_sound(rig: Rig) -> None:
    body = rig.call("GET", "/api/wake")[1]
    assert body == {"phrase": "Hey Tamakamo", "listening": True, "configured": True, "missing": [],
                    "samples": [{"id": "sample-1", "created": "2026-12-10T10:00:00+01:00", "seconds": 1.7}]}  # fmt: skip
    status, body, _ = rig.call("POST", "/api/wake/samples/record", {})
    assert status == 200 and body["sample"]["id"] == "sample-2" and body["reason"] is None and len(body["samples"]) == 2
    assert rig.output.cues == ["chime"]  # FRS-7: a confirmation sound, played by the app
    rig.input.next_take = SampleTake(None, "too_quiet", 0.8, -50.0)
    body = rig.call("POST", "/api/wake/samples/record", {})[1]
    assert body["sample"] is None and body["reason"] == "too_quiet" and rig.output.cues[-1] == "low"
    rig.input.next_take = SampleTake(None, "busy")
    rig.call("POST", "/api/wake/samples/record", {})
    assert rig.output.cues == ["chime", "low"]  # nothing was recorded: no sound


def test_audio_page_microphone_check(rig: Rig) -> None:
    """FRS-3: "say something" gives the verdict and level only, with the confirmation sounds."""
    status, body, _ = rig.call("POST", "/api/audio/check", {})
    assert status == 200 and body == {"reason": None, "speech_s": 1.4, "level_db": -26.0, "peak_db": -9.5}
    assert rig.output.cues == ["chime"]
    rig.input.next_check = MicCheck("too_quiet", 1.0, -51.0, -40.0)
    assert rig.call("POST", "/api/audio/check", {})[1]["reason"] == "too_quiet" and rig.output.cues[-1] == "low"
    rig.input.next_check = MicCheck("not_listening")
    rig.call("POST", "/api/audio/check", {})
    assert rig.output.cues == ["chime", "low"]


def test_wake_samples_play_delete_and_delete_all_after_confirmation(rig: Rig) -> None:
    assert rig.call("POST", "/api/wake/samples/sample-1/play", {})[0] == 200
    assert rig.output.cues == ["audio:10@16000"]  # through the app's player, never to the page
    assert rig.call("POST", "/api/wake/samples/missing/play", {})[0] == 404
    rig.call("POST", "/api/wake/samples/record", {})
    assert rig.call("DELETE", "/api/wake/samples/sample-1")[1]["samples"][0]["id"] == "sample-2"
    status, body, _ = rig.call("POST", "/api/wake/samples/delete_all", {})
    assert status == 409 and body["effect"] == "Delete 1 samples?" and rig.input.stored  # SEC-4: nothing yet
    assert rig.call("POST", "/api/wake/samples/delete_all", {}, confirm=body["confirm"])[1] == {"samples": []}
    assert rig.input.stored == []


def test_wake_phrase_text_and_check(rig: Rig) -> None:
    assert rig.call("PUT", "/api/wake", {"phrase": "  Hey   Tamakamo  "})[1]["phrase"] == "Hey Tamakamo"
    assert rig.call("PUT", "/api/wake", {"phrase": "x" * 61})[0] == 400
    body = rig.call("POST", "/api/wake/check", {"seconds": 20})[1]
    assert body == {"seconds": 20.0, "triggers": 3, "by_detector": {"dtw": 3, "sherpa_kws": 2}, "reason": None}


# --- Audio -----------------------------------------------------------------------------------------


def test_audio_page_lists_devices_and_changes_settings(rig: Rig) -> None:
    body = rig.call("GET", "/api/audio")[1]
    assert body["input"]["devices"] == ["Microphone (USB)", "Headset (WH Hands-Free AG Audio)"]
    assert body["output"]["devices"] == ["Speakers (USB)"] and body["input"]["capture_mode"] == "shared"
    assert body["echo"] == {"setting": "speex", "active": True, "failed": False, "delay_ms": 12.5}
    assert body["other_apps"] == {"mode": "duck", "duck_level": 0.2, "last_error": "COMError"}
    assert body["paused"] is False
    rig.input.paused = True  # the page says why there is no level and no sound from any microphone
    assert rig.call("GET", "/api/audio")[1]["paused"] is True
    rig.input.paused = False
    assert rig.call("PUT", "/api/audio", {"input_device": "Unknown mic"})[0] == 400  # only listed devices
    rig.input.device = lambda: __import__("tamakamo.contracts.common", fromlist=["DeviceStatus"]).DeviceStatus(  # type: ignore[method-assign]
        "Headset (WH Hands-Free AG Audio)", False)
    body = rig.call("PUT", "/api/audio", {"input_device": "Headset (WH Hands-Free AG Audio)"})[1]
    assert rig.settings.data["audio.input_device"] == {"name": "Headset (WH Hands-Free AG Audio)", "hostapi": "Windows WASAPI"}
    assert body["input"]["setting"] == "Headset (WH Hands-Free AG Audio)" and body["input"]["bluetooth"] is True
    rig.call("PUT", "/api/audio", {"echo_canceller": "none", "other_apps": {"mode": "pause", "duck_level": 0.35}})
    assert (rig.settings.data["audio.echo_canceller"], rig.settings.data["audio.other_apps.mode"]) == ("none", "pause")
    assert rig.settings.data["audio.other_apps.duck_level"] == 0.35
    assert rig.call("PUT", "/api/audio", {"other_apps": {"duck_level": 1.5}})[0] == 400
    assert rig.call("PUT", "/api/audio", {"echo_canceller": "webrtc"})[0] == 400
    assert rig.call("POST", "/api/audio/preview", {})[0] == 200 and rig.output.cues == ["chime"]


def test_a_chosen_device_passes_the_real_settings_schema(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """FRS-3: a chosen endpoint is stored as {name, hostapi}, as the schema and the audio modules read it
    (a bare name was refused as "invalid" on 2026-12-11; the stand-in settings had not checked it)."""
    from tamakamo.core.settings import SettingsStore
    from tamakamo.input.sources import WasapiSource
    from tamakamo.output.player import _chosen_name

    bus = EventBus(SessionClock())
    store = SettingsStore(tmp_path / "settings.yaml", bus)
    assert store.load() == []
    devices = [AudioDeviceInfo("Speakers (Sound Blaster X4)", "output", False),
               AudioDeviceInfo("Headphones (Bose Open Earbuds Ultra)", "output", True),
               AudioDeviceInfo("Microphone Array (Intel)", "input", True)]  # fmt: skip
    api = UiApi(UiBackends(bus=bus, settings=store, update_settings=store.update, strings=lambda lang: {},  # type: ignore[arg-type]
                           text=lambda key, lang: key, app_state=lambda: "idle", missing=lambda: [],
                           audio_devices=lambda: list(devices)))  # fmt: skip
    server = UiServer(all_routes(api), PageHub(bus, api).serve, port=0)
    server.start()
    try:
        rig = Rig(server, store, None, None, None, None)  # type: ignore[arg-type]
        status, body, _ = rig.call("PUT", "/api/audio", {"output_device": "Speakers (Sound Blaster X4)"})
        assert status == 200 and body["output"]["setting"] == "Speakers (Sound Blaster X4)"
        assert store.get("audio.output_device") == {"name": "Speakers (Sound Blaster X4)", "hostapi": "Windows WASAPI"}
        assert _chosen_name(store.get("audio.output_device")) == "Speakers (Sound Blaster X4)"  # the player follows it
        assert rig.call("PUT", "/api/audio", {"input_device": "Microphone Array (Intel)"})[0] == 200
        source = WasapiSource.__new__(WasapiSource)
        source._setting = lambda: store.get("audio.input_device")
        assert source._wanted_name() == "Microphone Array (Intel)"  # the microphone follows it
        del devices[0]  # unplugged: the page may keep it chosen
        assert rig.call("PUT", "/api/audio", {"output_device": "Speakers (Sound Blaster X4)"})[0] == 200
        assert rig.call("PUT", "/api/audio", {"output_device": "Other speakers"})[0] == 400
        assert rig.call("PUT", "/api/audio", {"output_device": "auto"})[1]["output"]["setting"] == "auto"
        assert store.get("audio.output_device") == "auto"
    finally:
        server.stop()
        bus.close()


def test_without_listening_the_pages_name_what_is_missing() -> None:
    """FRS-12: models missing means no input at all. The Audio and Wake pages and every call that needs
    the microphone say what is missing, instead of an unexplained "not_listening" (2026-12-11: the
    README's start command left listening unconfigured and the pages offered no way out)."""
    bus = EventBus(SessionClock())
    settings = FakeSettings()
    settings.data.update({"audio.input_device": "auto", "audio.output_device": "auto", "wake.phrase": "Hey Tamakamo"})
    missing = ["vad", "command_recognizer", "wake_kws"]
    backends = UiBackends(bus=bus, settings=settings, update_settings=settings.update, strings=lambda lang: {},  # type: ignore[arg-type]
                          text=lambda key, lang: key, app_state=lambda: "not_configured", missing=lambda: list(missing),
                          audio_devices=lambda: [AudioDeviceInfo("Microphone Array", "input", True)])  # fmt: skip
    api = UiApi(backends)
    server = UiServer(all_routes(api), PageHub(bus, api).serve, port=0)
    server.start()
    try:
        page = Rig(server, settings, None, None, None, None)  # type: ignore[arg-type]
        audio = page.call("GET", "/api/audio")[1]
        assert audio["configured"] is False and audio["missing"] == missing and audio["input"]["current"] is None
        assert page.call("GET", "/api/wake")[1]["missing"] == missing
        for method, path in (("POST", "/api/audio/check"), ("POST", "/api/wake/samples/record"), ("POST", "/api/wake/check")):
            status, body, _ = page.call(method, path, {})
            assert status == 409 and body == {"error": "not_configured", "missing": missing}, path
        assert page.call("PUT", "/api/audio", {"input_device": "Microphone Array"})[0] == 200  # the choice is still saved
    finally:
        server.stop()
        bus.close()


# --- Hotkeys -----------------------------------------------------------------------------------------


def test_a_refused_hotkey_keeps_the_previous_one(rig: Rig) -> None:
    body = rig.call("GET", "/api/hotkeys")[1]
    assert body["actions"][0] == {"action": "stop", "combination": "Ctrl+Alt+S", "active": "Ctrl+Alt+S", "default": "Ctrl+Alt+S"}
    status, body, _ = rig.call("PUT", "/api/hotkeys", {"action": "stop", "combination": "Ctrl+Alt+Del"})
    assert status == 409 and body["error"] == "taken" and rig.settings.data["hotkeys.stop"] == "Ctrl+Alt+S"
    assert rig.call("PUT", "/api/hotkeys", {"action": "stop", "combination": "Ctrl+Alt+X"})[0] == 200
    assert rig.settings.data["hotkeys.stop"] == "Ctrl+Alt+X" and rig.hotkeys.bound["stop"] == "Ctrl+Alt+X"
    assert rig.call("PUT", "/api/hotkeys", {"action": "exit", "combination": "Ctrl+Alt+Q"})[0] == 400
    rig.call("POST", "/api/hotkeys/restore", {})
    assert rig.settings.data["hotkeys.stop"] == "Ctrl+Alt+S"


# --- History settings ----------------------------------------------------------------------------------


def test_lowering_the_history_limit_below_the_stored_count_asks_first(rig: Rig) -> None:
    assert rig.call("GET", "/api/history/settings")[1] == {"enabled": True, "save_to_disk": True, "max_entries": 1000, "stored": 3}
    change = {"enabled": True, "save_to_disk": False, "max_entries": 1}
    status, body, _ = rig.call("PUT", "/api/history/settings", change)
    assert status == 409 and body["effect"] == "Delete 2 to keep 1?" and rig.settings.data["history.max_entries"] == 1000
    assert rig.call("PUT", "/api/history/settings", change, confirm=body["confirm"])[0] == 200
    assert (rig.settings.data["history.max_entries"], rig.settings.data["history.save_to_disk"]) == (1, False)
    assert rig.call("PUT", "/api/history/settings", {"enabled": True, "save_to_disk": True, "max_entries": 50})[0] == 200


# --- Log, System check, About ----------------------------------------------------------------------------


def test_log_system_diagnostics_and_about(rig: Rig) -> None:
    assert rig.call("GET", "/api/logs?limit=5")[1]["records"][0]["message"] == "x"
    assert rig.call("GET", "/api/system")[1]["items"][0]["values"] == {"cores": 8}
    status, data, response = rig.call("POST", "/api/diagnostics/export", {})
    assert status == 200 and response.getheader("Content-Type") == "application/zip"
    assert response.getheader("Content-Disposition") == 'attachment; filename="diag.zip"'
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["versions.json"]
    assert rig.call("GET", "/api/about")[1] == {"app": {"name": "Tamakamo"}}


def test_audio_page_echo_choice_for_the_output_in_use(rig: Rig) -> None:
    body = rig.call("PUT", "/api/audio", {"echo_device": {"name": "Speakers (USB)", "choice": "off"}})[1]
    assert rig.settings.get("audio.echo_devices") == {"Speakers (USB)": "off"} and "echo_device" in body
    rig.call("PUT", "/api/audio", {"echo_device": {"name": "Speakers (USB)", "choice": "auto"}})
    assert rig.settings.get("audio.echo_devices") == {}
    for wrong in ({"name": "Unknown speaker", "choice": "off"}, {"name": "Speakers (USB)", "choice": "maybe"}, "off"):
        assert rig.call("PUT", "/api/audio", {"echo_device": wrong})[0] == 400

