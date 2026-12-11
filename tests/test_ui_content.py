# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""LLM page and Responses and cues page (LLM-1 ... LLM-6, LLM-12, RSP-3 ... RSP-7, SEC-4): the user
response file, user cue sounds, the LLM test, and the page API over HTTP."""

import base64
import http.client
import io
import json
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tamakamo.contracts.llm import LlmDelta, LlmModelDetails, LlmStatus, LlmSuggestion, LlmTestResult
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.files import load_yaml_file
from tamakamo.core.responses import ResponseFiles
from tamakamo.llm.admin import LlmPageAdmin, parse_suggestions
from tamakamo.llm.prompt import PromptBuilder
from tamakamo.output.cues import PEAK, cue_sound, read_user_sound
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_ui import FakeSettings
from test_ui_settings import CueOutput

ROOT = Path(__file__).resolve().parents[1]


def wav_bytes(seconds: float, rate: int = 22050, channels: int = 2, amplitude: float = 0.9) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    mono = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    frames = np.repeat(mono, channels) if channels > 1 else mono
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames.tobytes())
    return buffer.getvalue()


# --- the user response file (RSP-3, RSP-7) ----------------------------------------------------------


def test_edits_go_to_the_user_file_and_restore_removes_them(tmp_path: Path) -> None:
    user_file = tmp_path / "responses.yaml"
    files = ResponseFiles(ROOT / "responses", user_file)
    files.load()
    entry = next(e for e in files.entries("en") if e.code == "not_recognized")
    assert entry.text == "Command not recognized" and not entry.edited and entry.mode is None
    assert files.set("en", "not_recognized", ["Sorry, which command?", "Please repeat"], None) == []
    assert files.text("not_recognized", "en") in ("Sorry, which command?", "Please repeat")
    assert files.set("en", "stopped", None, "words") == [] and files.mode("stopped", "en") == "words"
    data = load_yaml_file(user_file).data
    assert data == {"version": 1, "responses": {"en": {"not_recognized": {"text": ["Sorry, which command?", "Please repeat"]},
                                                        "stopped": {"mode": "words"}}}}  # fmt: skip
    reloaded = ResponseFiles(ROOT / "responses", user_file)
    reloaded.load()
    assert next(e for e in reloaded.entries("en") if e.code == "not_recognized").text == ("Sorry, which command?", "Please repeat")
    files.restore("en", "not_recognized")
    files.restore("en", "stopped")
    assert files.text("not_recognized", "en") == "Command not recognized" and files.mode("stopped", "en") == "cue"
    assert load_yaml_file(user_file).data == {"version": 1, "responses": {}}


def test_invalid_response_edits_change_nothing(tmp_path: Path) -> None:
    files = ResponseFiles(ROOT / "responses", tmp_path / "responses.yaml")
    files.load()
    assert files.set("en", "made_up", "x", None) and files.set("en", "busy", "x", "loud") and files.set("e n", "busy", "x", None)
    assert files.set("en", "busy", "x" * 600, None) and files.set("en", "busy", ["  "], None)
    assert not (tmp_path / "responses.yaml").exists()
    assert files.set("uk", "busy", "Скрипт ще працює", None) == []  # a language without a shipped set (RSP-2)
    assert files.text("busy", "uk") == "Скрипт ще працює"


# --- user cue sounds -------------------------------------------------------------------------------


def test_a_user_wav_becomes_a_short_quiet_mono_cue(tmp_path: Path) -> None:
    (tmp_path / "bell.wav").write_bytes(wav_bytes(3.0))
    sound = read_user_sound(tmp_path / "bell.wav")
    assert sound.size == 32000  # 16 kHz, cut to 2 s
    assert abs(float(np.max(np.abs(sound))) - PEAK) < 0.01  # no louder than the shipped cues
    assert np.array_equal(cue_sound("bell.wav", tmp_path), sound)
    (tmp_path / "broken.wav").write_bytes(b"RIFF....")
    assert np.array_equal(cue_sound("broken.wav", tmp_path), cue_sound("chime"))
    assert np.array_equal(cue_sound("../bell.wav", tmp_path), cue_sound("chime"))  # only names, never paths


# --- the LLM test (LLM-4) ----------------------------------------------------------------------------


@dataclass
class FakeService:
    deltas: list[LlmDelta]
    model_id: str = "mistral"
    prompt: PromptBuilder = field(default_factory=PromptBuilder)
    requests: list[Any] = field(default_factory=list)

    def status(self) -> LlmStatus:
        return LlmStatus("available", "mistral")

    def stream(self, req: Any, cancel: Any) -> Iterator[LlmDelta]:
        self.requests.append(req)
        for delta in self.deltas:
            time.sleep(0.05)
            yield delta


@dataclass
class FakeModel:
    key: str
    title: str = "Mistral"
    max_context_length: int = 131072
    loaded: bool = True
    reasoning_capable: bool = False
    size_bytes: int | None = 14_000_000_000
    quantization: str | None = "Q4_K_M"
    params: str | None = "24B"


class FakeProvider:
    def __init__(self, cannot_stop_reasoning: bool = False) -> None:
        self.cannot = cannot_stop_reasoning

    def model_details(self) -> list[FakeModel]:
        return [FakeModel("mistral")]

    def reasoning_warning(self, model_id: str) -> bool:
        return self.cannot


def test_the_llm_test_measures_and_suggests_causes() -> None:
    service = FakeService([LlmDelta("Hello! "), LlmDelta("Paris is "), LlmDelta("the capital.")])
    admin = LlmPageAdmin(lambda: service, lambda: FakeProvider(), installed=lambda: True)  # type: ignore[arg-type,return-value]
    result = admin.test("en", ("en", "ru"))
    assert result.error is None and result.text == "Hello! Paris is the capital."
    assert result.first_piece_s is not None and 0.04 <= result.first_piece_s < result.total_s
    assert result.chars_per_s and result.chars_per_s > 0
    assert service.requests[0].allowed_languages == ("en", "ru") and service.requests[0].history == ()
    empty = LlmPageAdmin(lambda: FakeService([]), lambda: FakeProvider(cannot_stop_reasoning=True))  # type: ignore[arg-type,return-value]
    assert (empty.test("en", ("en",)).error, empty.test("en", ("en",)).hint) == ("llm_empty", "llm.hint.reasoning")
    failing = LlmPageAdmin(lambda: FakeService([LlmDelta("", error="llm_unavailable")]), lambda: FakeProvider())  # type: ignore[arg-type,return-value]
    assert failing.test("en", ("en",)).hint == "llm.hint.unavailable"
    none = LlmPageAdmin(lambda: None, lambda: None)
    assert none.test("en", ("en",)).hint == "llm.hint.no_model" and none.models() == []
    assert admin.models()[0] == LlmModelDetails("mistral", "Mistral", 131072, True, False, 14_000_000_000, "Q4_K_M", "24B")
    prompt = admin.service_prompt("ru", ("ru", "en"))
    assert "<ru>...</ru> Russian, <en>...</en> English" in prompt


def test_suggestions_are_parsed_by_key_and_cleaned() -> None:
    text = '<de>p0: "Echo".</de>\np1: Tonprüfung!\nnote: ignore\np0: again\n- `p2`: Wiederhole'
    assert parse_suggestions(text, {"p0", "p1", "p2"}, "phrases") == {"p0": "Echo", "p1": "Tonprüfung", "p2": "Wiederhole"}
    assert parse_suggestions("busy: Das Skript läuft noch.", {"busy"}, "responses") == {"busy": "Das Skript läuft noch."}


def test_a_suggestion_is_one_request_through_the_service() -> None:
    """LNG-11: outside history, through the service's queue; the reply is parsed by key."""
    service = FakeService([LlmDelta("p0: eco\n"), LlmDelta("p1: prova "), LlmDelta("audio")])
    admin = LlmPageAdmin(lambda: service, lambda: FakeProvider())  # type: ignore[arg-type,return-value]
    result = admin.suggest({"p0": "echo", "p1": "sound check"}, "en", "pt", "phrases")
    assert result.texts == {"p0": "eco", "p1": "prova audio"} and result.error is None
    req = service.requests[0]
    assert "Portuguese" in req.command_prompt and "p1: sound check" in req.command_prompt
    assert req.history == () and req.answer_language == "pt" and req.action_type == "llm.translate"
    assert LlmPageAdmin(lambda: None, lambda: None).suggest({"a": "b"}, "en", "pt", "responses").error == "llm_unavailable"
    nothing = LlmPageAdmin(lambda: FakeService([LlmDelta("I cannot help")]), lambda: FakeProvider())  # type: ignore[arg-type,return-value]
    assert nothing.suggest({"a": "b"}, "en", "pt", "responses").error == "llm_empty"
    failing = LlmPageAdmin(lambda: FakeService([LlmDelta("", error="llm_timeout")]), lambda: FakeProvider())  # type: ignore[arg-type,return-value]
    assert failing.suggest({"a": "b"}, "en", "pt", "responses").error == "llm_timeout"


# --- the pages over HTTP -------------------------------------------------------------------------------


class FakeLlmAdmin:
    def __init__(self) -> None:
        self.tests: list[tuple[str, tuple[str, ...]]] = []
        self.suggestions: list[tuple[dict[str, str], str, str, str]] = []

    def status(self) -> LlmStatus:
        return LlmStatus("not_running")

    def installed(self) -> bool:
        return False

    def models(self) -> list[LlmModelDetails]:
        return []

    def is_local(self, address: str) -> bool:
        return "127.0.0.1" in address or "localhost" in address

    def reasoning_warning(self) -> bool:
        return False

    def test(self, answer_language: str, languages: tuple[str, ...]) -> LlmTestResult:
        self.tests.append((answer_language, languages))
        return LlmTestResult("Hi", 0.4, 1.2, 25.0)

    def service_prompt(self, answer_language: str, languages: tuple[str, ...]) -> str:
        return f"prompt for {answer_language}"

    def suggest(self, texts: dict[str, str], source: str, target: str, kind: str) -> LlmSuggestion:
        self.suggestions.append((dict(texts), source, target, kind))
        return LlmSuggestion({code: f"[{target}] {text}" for code, text in texts.items()})


@dataclass
class Rig:
    server: UiServer
    settings: FakeSettings
    output: CueOutput
    llm: FakeLlmAdmin
    responses: ResponseFiles
    sounds: dict[str, bytes]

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
def rig(tmp_path: Path) -> Iterator[Rig]:
    bus = EventBus(SessionClock())
    settings, output, llm = FakeSettings(), CueOutput(), FakeLlmAdmin()
    settings.data.update({"languages.output": ["ru", "en"], "llm.model": "", "llm.settings": {}, "responses.mode": "words",
                          "cues.volume": 0.5, "cues.listening.sound": "tick", "cues.listening.enabled": True,
                          "cues.response.sound": "chime"})  # fmt: skip
    responses = ResponseFiles(ROOT / "responses", tmp_path / "responses.yaml")
    responses.load()
    sounds: dict[str, bytes] = {}

    def save(name: str, data: bytes) -> str:
        if not data.startswith(b"RIFF"):
            raise ValueError("not a WAV")
        sounds[name] = data
        return name

    texts = {"confirm.llm_address": "Use {address}?", "confirm.llm_address_remote": "{address} is remote. Use it?"}
    backends = UiBackends(
        bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
        strings=lambda lang: texts, text=lambda key, lang: texts.get(key, key), app_state=lambda: "idle",
        missing=lambda: [], output=output, llm_admin=llm, responses=responses,  # type: ignore[arg-type]
        user_sounds=lambda: sorted(sounds), save_user_sound=save,
    )  # fmt: skip
    api = UiApi(backends)
    server = UiServer(all_routes(api), PageHub(bus, api).serve, port=0)
    server.start()
    try:
        yield Rig(server, settings, output, llm, responses, sounds)
    finally:
        server.stop()
        bus.close()


def test_llm_page_state_settings_and_test(rig: Rig) -> None:
    status, body = rig.call("GET", "/api/llm")
    assert body["status"] == {"state": "not_running", "model_loaded": None} and body["installed"] is False
    assert body["address"] == "http://127.0.0.1:1234" and body["local"] is True and body["context_length"] == 8192
    rig.call("PUT", "/api/llm", {"model": "mistral", "context_length": 16384, "recognition_hint": False})
    assert rig.settings.data["llm.model"] == "mistral" and rig.settings.data["llm.settings.context_length"] == 16384
    assert rig.settings.data["llm.prompt.recognition_hint"] is False
    assert rig.call("PUT", "/api/llm", {"context_length": 10})[0] == 400
    assert rig.call("POST", "/api/llm/test", {})[1]["chars_per_s"] == 25.0
    assert rig.llm.tests == [("ru", ("ru", "en"))]  # the output profile's answer language
    assert rig.call("GET", "/api/llm/prompt")[1] == {"text": "prompt for ru"}


def test_an_address_change_is_confirmed_in_the_page_and_a_remote_one_warns(rig: Rig) -> None:
    status, body = rig.call("PUT", "/api/llm/address", {"address": "http://localhost:4321/"})
    assert status == 409 and body["effect"] == "Use http://localhost:4321?" and "llm.settings.address" not in rig.settings.data
    assert rig.call("PUT", "/api/llm/address", {"address": "http://localhost:4321"}, confirm=body["confirm"])[0] == 200
    assert rig.settings.data["llm.settings.address"] == "http://localhost:4321"
    status, body = rig.call("PUT", "/api/llm/address", {"address": "http://192.168.1.20:1234"})
    assert status == 409 and body["effect"] == "http://192.168.1.20:1234 is remote. Use it?"  # LLM-1
    assert rig.call("PUT", "/api/llm/address", {"address": "ftp://x"})[0] == 400


def test_responses_page_edits_previews_and_restores(rig: Rig) -> None:
    body = rig.call("GET", "/api/responses")[1]
    assert body["languages"] == ["ru", "en"] and body["mode"] == "words"
    stopped = next(e for e in body["entries"]["en"] if e["code"] == "stopped")
    assert stopped["mode"] == "cue" and stopped["default_mode"] == "cue" and not stopped["edited"]
    body = rig.call("PUT", "/api/responses/en/busy", {"text": ["Still running", "Busy"], "mode": "both"})[1]
    busy = next(e for e in body["entries"]["en"] if e["code"] == "busy")
    assert busy["text"] == ["Still running", "Busy"] and busy["mode"] == "both" and busy["edited"]
    assert rig.call("PUT", "/api/responses/en/busy", {"mode": "shout"})[0] == 400
    assert rig.call("POST", "/api/responses/ru/busy/preview", {})[0] == 200 and rig.output.cues == ["preview:busy:ru"]
    body = rig.call("POST", "/api/responses/en/busy/restore", {})[1]
    assert not next(e for e in body["entries"]["en"] if e["code"] == "busy")["edited"]
    rig.call("PUT", "/api/responses/settings", {"mode": "both", "speak_reason": True})
    assert (rig.settings.data["responses.mode"], rig.settings.data["responses.speak_reason"]) == ("both", True)


def test_missing_response_texts_are_suggested_and_saved_only_by_the_user(rig: Rig) -> None:
    """LNG-11, RSP-2: a language without shipped texts gets LLM suggestions for confirmation."""
    rig.settings.data["languages.output"] = ["ru", "en", "pt"]
    entries = rig.call("GET", "/api/responses")[1]["entries"]["pt"]
    assert entries and all(e["text"] is None for e in entries)
    status, body = rig.call("POST", "/api/responses/suggest", {"language": "pt"})
    assert status == 200 and body["error"] is None
    assert body["suggestions"]["busy"] == "[pt] That script is still running"
    texts, source, target, kind = rig.llm.suggestions[0]
    assert (source, target, kind) == ("en", "pt", "responses") and set(texts) == {e["code"] for e in entries}
    assert all(e["text"] is None for e in rig.call("GET", "/api/responses")[1]["entries"]["pt"])  # nothing applied
    assert rig.call("POST", "/api/responses/suggest", {"language": "ru"})[1]["suggestions"] == {}  # shipped: nothing asked
    assert len(rig.llm.suggestions) == 1
    assert rig.call("POST", "/api/responses/suggest", {"language": "zz"})[0] == 400


def test_cues_page_switches_sounds_previews_and_uploads(rig: Rig) -> None:
    body = rig.call("GET", "/api/cues")[1]
    assert body["sounds"] == {"shipped": ["tick", "click", "low", "drop", "chime"], "user": []}
    assert next(c for c in body["cues"] if c["name"] == "response")["enabled"] is None  # no switch (RSP-4)
    assert rig.call("PUT", "/api/cues/response", {"enabled": False})[0] == 400
    rig.call("PUT", "/api/cues/listening", {"enabled": False, "sound": "drop"})
    assert (rig.settings.data["cues.listening.enabled"], rig.settings.data["cues.listening.sound"]) == (False, "drop")
    assert rig.call("PUT", "/api/cues/listening", {"sound": "../../x.wav"})[0] == 400
    data = base64.b64encode(wav_bytes(0.3)).decode()
    status, body = rig.call("POST", "/api/cues/sounds", {"name": "bell.wav", "data": data})
    assert status == 200 and body["sounds"]["user"] == ["bell.wav"]
    assert rig.call("POST", "/api/cues/sounds", {"name": "x.wav", "data": base64.b64encode(b"nope").decode()})[0] == 400
    rig.call("PUT", "/api/cues/listening", {"sound": "bell.wav"})
    rig.call("POST", "/api/cues/listening/preview", {})
    assert rig.output.cues == ["bell.wav"]
    rig.call("PUT", "/api/cues", {"volume": 0.3})
    assert rig.settings.data["cues.volume"] == 0.3 and rig.call("PUT", "/api/cues", {"volume": 3})[0] == 400
