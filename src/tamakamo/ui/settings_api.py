# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the settings pages Wake phrase, Audio, Hotkeys, History, Log, System check and About
(architecture 5.5; FRS-2, FRS-3, FRS-7, FRS-15, HIS-7, HIS-9, NFR-6, REL-5, SEC-7).

Settings are written through ``update_settings`` (validated; nothing changes on errors) and ``app``
applies a change where it acts (device reopen, canceller switch, history storage). Previews and
confirmation sounds play through the app's player (``OutputAdmin``); no audio reaches a page.
"""

import re
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from tamakamo.contracts.input import MicCheck, SampleTake, WakeSample
from tamakamo.ui.api import UiApi, _bad, _field
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

HOTKEY_ACTIONS = ("stop", "pause_listening")
HOTKEY_DEFAULTS = {"stop": "Ctrl+Alt+S", "pause_listening": "Ctrl+Alt+M"}
OTHER_APPS_MODES = ("none", "duck", "pause")
BLUETOOTH_HINTS = re.compile(r"hands-free|bluetooth|\bbt\b|headset", re.IGNORECASE)
"""Endpoint names of Bluetooth headsets (their telephony profile degrades playback; FRS-3)."""
CONFIRM_SOUND, REFUSE_SOUND = "chime", "low"
MAX_PHRASE = 60


def sample_json(sample: WakeSample) -> dict[str, Any]:
    return {"id": sample.id, "created": sample.created, "seconds": sample.seconds}


WASAPI = "Windows WASAPI"


def _device_name(value: Any) -> str:
    """``audio.input_device`` / ``audio.output_device`` as the page shows it: ``auto`` or the endpoint name."""
    if isinstance(value, Mapping):
        return str(value.get("name") or "auto")
    return str(value) if isinstance(value, str) and value else "auto"

class SettingsApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/wake", self.wake),
            ("PUT", "/api/wake", self.set_wake),
            ("POST", "/api/wake/samples/record", self.record_sample),
            ("POST", "/api/wake/samples/delete_all", self.delete_samples),
            ("POST", "/api/wake/samples/{sample_id}/play", self.play_sample),
            ("DELETE", "/api/wake/samples/{sample_id}", self.delete_sample),
            ("POST", "/api/wake/check", self.check_wake),
            ("GET", "/api/audio", self.audio),
            ("PUT", "/api/audio", self.set_audio),
            ("POST", "/api/audio/preview", self.preview_output),
            ("POST", "/api/audio/check", self.check_microphone),
            ("GET", "/api/hotkeys", self.hotkeys),
            ("PUT", "/api/hotkeys", self.set_hotkey),
            ("POST", "/api/hotkeys/restore", self.restore_hotkeys),
            ("GET", "/api/history/settings", self.history_settings),
            ("PUT", "/api/history/settings", self.set_history_settings),
            ("GET", "/api/logs", self.logs),
            ("GET", "/api/system", self.system),
            ("POST", "/api/diagnostics/export", self.diagnostics),
            ("GET", "/api/about", self.about),
        ]

    def _update(self, changes: Mapping[str, Any]) -> ApiResponse | None:
        errors = self.b.update_settings(changes)
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": [str(e) for e in errors]})
        return None

    # --- Wake phrase (FRS-7, SEC-7) ------------------------------------------------------------------

    def wake(self, _: ApiRequest) -> ApiResponse:
        inp = self.b.input
        return ApiResponse(body={
            "phrase": str(self.b.settings.get("wake.phrase", "")),
            "listening": inp is not None,
            "configured": inp is not None,
            "missing": self.b.missing(),
            "samples": [sample_json(s) for s in inp.samples()] if inp is not None else [],
        })  # fmt: skip

    def set_wake(self, request: ApiRequest) -> ApiResponse:
        phrase = _field(request, "phrase", str)
        if phrase is None or len(phrase.strip()) > MAX_PHRASE:
            return _bad("phrase")
        refused = self._update({"wake.phrase": " ".join(phrase.split())})
        return refused or self.wake(request)

    def _not_configured(self) -> ApiResponse:
        """Listening has no input at all: models are missing (FRS-12). The page names them."""
        return ApiResponse(409, {"error": "not_configured", "missing": self.b.missing()})

    def record_sample(self, _: ApiRequest) -> ApiResponse:
        inp = self.b.input
        if inp is None:
            return self._not_configured()
        take: SampleTake = inp.record_sample()
        if self.b.output is not None and take.reason not in ("busy", "not_listening"):
            self.b.output.play_cue(CONFIRM_SOUND if take.sample is not None else REFUSE_SOUND)
        return ApiResponse(body={
            "sample": sample_json(take.sample) if take.sample else None,
            "reason": take.reason, "speech_s": take.speech_s, "level_db": take.level_db,
            "samples": [sample_json(s) for s in inp.samples()],
        })  # fmt: skip

    def check_microphone(self, _: ApiRequest) -> ApiResponse:
        """FRS-3: "say something"; the result only, never audio."""
        inp = self.b.input
        if inp is None:
            return self._not_configured()
        result: MicCheck = inp.check_microphone()
        if self.b.output is not None and result.reason not in ("busy", "not_listening"):
            self.b.output.play_cue(CONFIRM_SOUND if result.reason is None else REFUSE_SOUND)
        return ApiResponse(body=asdict(result))

    def delete_sample(self, request: ApiRequest) -> ApiResponse:
        if self.b.input is None or not self.b.input.delete_sample(request.params["sample_id"]):
            return ApiResponse(404, {"error": "no_sample"})
        return ApiResponse(body={"samples": [sample_json(s) for s in self.b.input.samples()]})

    def delete_samples(self, request: ApiRequest) -> ApiResponse:
        inp = self.b.input
        if inp is None:
            return self._not_configured()
        effect = self.b.text("confirm.wake_delete_all", self.api.language()).replace("{count}", str(len(inp.samples())))
        refused = self.api.confirmations.check(request, "wake.delete_all", effect)
        if refused is not None:
            return refused
        inp.delete_samples()
        return ApiResponse(body={"samples": []})

    def play_sample(self, request: ApiRequest) -> ApiResponse:
        inp = self.b.input
        audio = getattr(inp, "sample_audio", lambda _: None)(request.params["sample_id"]) if inp else None
        if audio is None or self.b.output is None:
            return ApiResponse(404, {"error": "no_sample"})
        self.b.output.play_audio(audio, 16000)
        return ApiResponse(body={"ok": True})

    def check_wake(self, request: ApiRequest) -> ApiResponse:
        inp = self.b.input
        if inp is None:
            return self._not_configured()
        seconds = _field(request, "seconds", int) or 20
        result = inp.check_wake(float(seconds))
        return ApiResponse(body={"seconds": result.seconds, "triggers": result.triggers,
                                 "by_detector": dict(result.by_detector), "reason": result.reason})  # fmt: skip

    # --- Audio (FRS-3, D10, D11, D31, RUN-13) -------------------------------------------------------

    def audio(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        chosen = lambda key: _device_name(get(key, "auto"))  # noqa: E731
        devices = self.b.audio_devices()
        inputs = [d.name for d in devices if d.kind == "input"]
        outputs = [d.name for d in devices if d.kind == "output"]
        current = self.api.devices()
        in_name = (current["input"] or {}).get("name") or ""
        echo = self.b.input.echo_status() if self.b.input is not None else None
        paused = bool(getattr(self.b.input, "paused", False)) if self.b.input is not None else False
        return ApiResponse(body={
            "paused": paused,  # the microphone stays closed while paused: no level, no check
            "configured": self.b.input is not None,  # without models nothing opens the microphone
            "missing": self.b.missing(),
            "input": {"setting": chosen("audio.input_device"), "devices": inputs, "current": current["input"],
                      "bluetooth": bool(BLUETOOTH_HINTS.search(in_name)), "capture_mode": "shared"},
            "output": {"setting": chosen("audio.output_device"), "devices": outputs, "current": current["output"]},
            "echo": asdict(echo) if echo is not None else {"setting": get("audio.echo_canceller", "speex"),
                                                           "active": False, "failed": False, "delay_ms": 0.0},
            "echo_device": self.b.echo_device() if self.b.echo_device is not None else None,
            "other_apps": {"mode": get("audio.other_apps.mode", "duck"),
                           "duck_level": get("audio.other_apps.duck_level", 0.2),
                           "last_error": self.b.other_audio_error()},
        })  # fmt: skip

    def set_audio(self, request: ApiRequest) -> ApiResponse:
        body = request.body if isinstance(request.body, dict) else {}
        changes: dict[str, Any] = {}
        devices = self.b.audio_devices()
        for key, kind in (("input_device", "input"), ("output_device", "output")):
            if key in body:
                value = body[key]
                stored = _device_name(self.b.settings.get(f"audio.{key}", "auto"))
                listed = {d.name for d in devices if d.kind == kind}
                if not isinstance(value, str) or (value != "auto" and value not in listed and value != stored):
                    return _bad(key)  # a listed endpoint, or the chosen one while it is unplugged
                # FRS-3: "auto" or the full WASAPI endpoint name, never a bare name (section 4.1)
                changes[f"audio.{key}"] = "auto" if value == "auto" else {"name": value, "hostapi": WASAPI}
        if "echo_canceller" in body:
            if body["echo_canceller"] not in ("speex", "none"):
                return _bad("echo_canceller")
            changes["audio.echo_canceller"] = body["echo_canceller"]
        device = body.get("echo_device")
        if device is not None:
            choices = dict(self.b.settings.get("audio.echo_devices", {}) or {})
            name = device.get("name") if isinstance(device, dict) else None
            listed = {d.name for d in devices if d.kind == "output"} | set(choices)
            if not isinstance(name, str) or name not in listed or device.get("choice") not in ("auto", "on", "off"):
                return _bad("echo_device")
            choices.pop(name, None)
            if device["choice"] != "auto":
                choices[name] = device["choice"]
            changes["audio.echo_devices"] = choices
        other = body.get("other_apps")
        if other is not None:
            if not isinstance(other, dict):
                return _bad("other_apps")
            if "mode" in other:
                if other["mode"] not in OTHER_APPS_MODES:
                    return _bad("other_apps.mode")
                changes["audio.other_apps.mode"] = other["mode"]
            if "duck_level" in other:
                level = other["duck_level"]
                if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.0 <= level <= 1.0:
                    return _bad("other_apps.duck_level")
                changes["audio.other_apps.duck_level"] = round(float(level), 2)
        if not changes:
            return _bad("nothing")
        refused = self._update(changes)
        return refused or self.audio(request)

    def preview_output(self, _: ApiRequest) -> ApiResponse:
        if self.b.output is None:
            return ApiResponse(409, {"error": "no_output"})
        self.b.output.play_cue(CONFIRM_SOUND)
        return ApiResponse(body={"ok": True})

    # --- Hotkeys (FRS-15) --------------------------------------------------------------------------

    def hotkeys(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        binding = self.b.hotkey_binding
        return ApiResponse(body={
            "available": self.b.bind_hotkey is not None,
            "actions": [{"action": a, "combination": str(get(f"hotkeys.{a}", "")),
                         "active": binding(a) if binding else None, "default": HOTKEY_DEFAULTS[a]}
                        for a in HOTKEY_ACTIONS],
        })  # fmt: skip

    def _bind(self, action: str, combination: str) -> ApiResponse | None:
        if self.b.bind_hotkey is None:
            return ApiResponse(409, {"error": "not_available"})
        reason = self.b.bind_hotkey(action, combination)
        if reason is not None:
            return ApiResponse(409, {"error": reason, "action": action})  # the previous binding stays
        return self._update({f"hotkeys.{action}": combination})

    def set_hotkey(self, request: ApiRequest) -> ApiResponse:
        action = _field(request, "action", str)
        combination = _field(request, "combination", str)
        if action not in HOTKEY_ACTIONS or not combination or len(combination) > 40:
            return _bad("action" if action not in HOTKEY_ACTIONS else "combination")
        refused = self._bind(action, combination.strip())
        return refused or self.hotkeys(request)

    def restore_hotkeys(self, request: ApiRequest) -> ApiResponse:
        for action, combination in HOTKEY_DEFAULTS.items():
            refused = self._bind(action, combination)
            if refused is not None:
                return refused
        return self.hotkeys(request)

    # --- History settings (HIS-7, HIS-9) -----------------------------------------------------------

    def _stored(self) -> int:
        return len(self.b.history.page(None, 1_000_000)) if self.b.history is not None else 0

    def history_settings(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        return ApiResponse(body={"enabled": bool(get("history.enabled", True)),
                                 "save_to_disk": bool(get("history.save_to_disk", True)),
                                 "max_entries": int(get("history.max_entries", 1000)), "stored": self._stored()})  # fmt: skip

    def set_history_settings(self, request: ApiRequest) -> ApiResponse:
        enabled = _field(request, "enabled", bool)
        save = _field(request, "save_to_disk", bool)
        limit = _field(request, "max_entries", int)
        if enabled is None or save is None or limit is None or isinstance(limit, bool):
            return _bad("history")
        stored = self._stored()
        if limit < stored:
            effect = self.b.text("confirm.history_limit", self.api.language())
            effect = effect.replace("{count}", str(stored - limit)).replace("{limit}", str(limit))
            refused = self.api.confirmations.check(request, f"history.limit:{limit}", effect)
            if refused is not None:
                return refused
        error = self._update({"history.enabled": enabled, "history.save_to_disk": save, "history.max_entries": limit})
        return error or self.history_settings(request)

    # --- Log, System check, About (NFR-6, FRS-2, REL-5) --------------------------------------------

    def logs(self, request: ApiRequest) -> ApiResponse:
        try:
            limit = max(1, min(1000, int(request.query.get("limit", "300"))))
        except ValueError:
            limit = 300
        return ApiResponse(body={"records": self.b.log_tail(limit)})

    def system(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body=self.b.system_check())

    def diagnostics(self, _: ApiRequest) -> ApiResponse:
        if self.b.diagnostics is None:
            return ApiResponse(409, {"error": "not_available"})
        name, data = self.b.diagnostics()
        return ApiResponse(data=data, content_type="application/zip", filename=name)

    def about(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body=self.b.about())


def all_routes(api: UiApi) -> list[Route]:
    """Every page route: the main screen and General page plus these settings pages."""
    from tamakamo.ui.catalog_api import CatalogApi
    from tamakamo.ui.commands_api import CommandsApi
    from tamakamo.ui.content_api import ContentApi
    from tamakamo.ui.scripts_api import ScriptsApi
    from tamakamo.ui.wizard_api import WizardApi

    return (api.routes() + SettingsApi(api).routes() + ContentApi(api).routes() + CatalogApi(api).routes()
            + CommandsApi(api).routes() + ScriptsApi(api).routes() + WizardApi(api).routes())  # fmt: skip
