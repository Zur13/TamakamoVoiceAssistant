# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the LLM page and the Responses and cues page (LLM-1 ... LLM-6, LLM-12, RSP-3 ... RSP-6).

The LM Studio address changes only after confirmation in the page (SEC-4); a non-local address also
warns that speech and answers leave the computer (LLM-1). Previews play through the app's player.
"""

import base64
import binascii
from typing import Any

from tamakamo.ui.api import UiApi, _bad, _field
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

SHIPPED_SOUNDS = ("tick", "click", "low", "drop", "chime")
CUES = ("listening", "intake_closed", "not_recognized", "stopped", "response")
RESPONSE_MODES = ("words", "cue", "both")
MAX_UPLOAD = 1_400_000  # base64 of a 1 MB WAV


class ContentApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/llm", self.llm),
            ("PUT", "/api/llm", self.set_llm),
            ("PUT", "/api/llm/address", self.set_address),
            ("POST", "/api/llm/test", self.test_llm),
            ("GET", "/api/llm/prompt", self.prompt),
            ("GET", "/api/responses", self.responses),
            ("PUT", "/api/responses/settings", self.set_response_settings),
            ("POST", "/api/responses/suggest", self.suggest_responses),
            ("PUT", "/api/responses/{language}/{code}", self.set_response),
            ("POST", "/api/responses/{language}/{code}/restore", self.restore_response),
            ("POST", "/api/responses/{language}/{code}/preview", self.preview_response),
            ("GET", "/api/cues", self.cues),
            ("PUT", "/api/cues", self.set_cue_volume),
            ("POST", "/api/cues/sounds", self.upload_sound),
            ("PUT", "/api/cues/{name}", self.set_cue),
            ("POST", "/api/cues/{name}/preview", self.preview_cue),
        ]

    def _update(self, changes: dict[str, Any]) -> ApiResponse | None:
        errors = self.b.update_settings(changes)
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": [str(e) for e in errors]})
        return None

    def _profile(self) -> tuple[str, tuple[str, ...]]:
        output = tuple(self.b.settings.get("languages.output", ["en"]) or ["en"])
        return output[0], output

    # --- LLM page ------------------------------------------------------------------------------------

    def llm(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        admin = self.b.llm_admin
        settings = dict(get("llm.settings", {}) or {})
        address = str(settings.get("address") or "http://127.0.0.1:1234")
        body: dict[str, Any] = {
            "provider": str(get("llm.provider", "lmstudio")),
            "address": address,
            "context_length": int(settings.get("context_length") or 8192),
            "model": str(get("llm.model", "")),
            "recognition_hint": bool(get("llm.prompt.recognition_hint", True)),
            "available": admin is not None,
        }
        if admin is not None:
            status = admin.status()
            body.update({
                "local": admin.is_local(address), "installed": admin.installed(),
                "status": {"state": status.state, "model_loaded": status.model_loaded},
                "models": [{"id": m.id, "title": m.title, "context": m.max_context_length, "loaded": m.loaded,
                            "reasoning": m.reasoning_capable, "size_bytes": m.size_bytes,
                            "quantization": m.quantization, "params": m.params} for m in admin.models()],
                "reasoning_warning": admin.reasoning_warning(),
            })  # fmt: skip
        return ApiResponse(body=body)

    def set_llm(self, request: ApiRequest) -> ApiResponse:
        body = request.body if isinstance(request.body, dict) else {}
        changes: dict[str, Any] = {}
        if "model" in body:
            if not isinstance(body["model"], str) or len(body["model"]) > 300:
                return _bad("model")
            changes["llm.model"] = body["model"]
        if "context_length" in body:
            value = body["context_length"]
            if isinstance(value, bool) or not isinstance(value, int) or not 1024 <= value <= 1_048_576:
                return _bad("context_length")
            changes["llm.settings.context_length"] = value
        if "recognition_hint" in body:
            if not isinstance(body["recognition_hint"], bool):
                return _bad("recognition_hint")
            changes["llm.prompt.recognition_hint"] = body["recognition_hint"]
        if not changes:
            return _bad("nothing")
        return self._update(changes) or self.llm(request)

    def set_address(self, request: ApiRequest) -> ApiResponse:
        address = (_field(request, "address", str) or "").strip().rstrip("/")
        if not address.startswith(("http://", "https://")) or len(address) > 200 or " " in address:
            return _bad("address")
        admin = self.b.llm_admin
        local = admin.is_local(address) if admin is not None else True
        key = "confirm.llm_address" if local else "confirm.llm_address_remote"
        effect = self.b.text(key, self.api.language()).replace("{address}", address)
        refused = self.api.confirmations.check(request, f"llm.address:{address}", effect)
        if refused is not None:
            return refused
        return self._update({"llm.settings.address": address}) or self.llm(request)

    def test_llm(self, _: ApiRequest) -> ApiResponse:
        admin = self.b.llm_admin
        if admin is None:
            return ApiResponse(409, {"error": "not_available"})
        language, languages = self._profile()
        result = admin.test(language, languages)
        return ApiResponse(body={"text": result.text, "first_piece_s": result.first_piece_s, "total_s": result.total_s,
                                 "chars_per_s": result.chars_per_s, "error": result.error, "hint": result.hint})  # fmt: skip

    def prompt(self, _: ApiRequest) -> ApiResponse:
        admin = self.b.llm_admin
        language, languages = self._profile()
        return ApiResponse(body={"text": admin.service_prompt(language, languages) if admin is not None else ""})

    # --- Responses (RSP-3, RSP-5, RSP-6) --------------------------------------------------------------

    def responses(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        _, languages = self._profile()
        catalog = self.b.responses
        entries = {}
        for language in languages:
            entries[language] = [
                {"code": e.code, "text": list(e.text) if isinstance(e.text, tuple) else e.text,
                 "default_text": list(e.default_text) if isinstance(e.default_text, tuple) else e.default_text,
                 "mode": e.mode, "default_mode": e.default_mode, "edited": e.edited}
                for e in (catalog.entries(language) if catalog is not None else [])
            ]  # fmt: skip
        return ApiResponse(body={"mode": str(get("responses.mode", "words")), "speak_reason": bool(get("responses.speak_reason", False)),
                                 "languages": list(languages), "entries": entries})  # fmt: skip

    def suggest_responses(self, request: ApiRequest) -> ApiResponse:
        """LNG-11: texts for the responses a language has none for, translated from English by the LLM;
        the page fills them in and the user saves each one."""
        body = request.body if isinstance(request.body, dict) else {}
        language = body.get("language")
        _, languages = self._profile()
        catalog = self.b.responses
        if not isinstance(language, str) or language not in languages or catalog is None:
            return _bad("language")
        english = {e.code: e.text for e in catalog.entries("en")}
        texts = {}
        for entry in catalog.entries(language):
            source = english.get(entry.code)
            if entry.text is None and source:
                texts[entry.code] = source[0] if isinstance(source, tuple) else source
        if not texts:
            return ApiResponse(body={"language": language, "suggestions": {}, "error": None})
        if self.b.llm_admin is None:
            return ApiResponse(body={"language": language, "suggestions": {}, "error": "llm_unavailable"})
        result = self.b.llm_admin.suggest(texts, "en", language, "responses")
        return ApiResponse(body={"language": language, "suggestions": dict(result.texts), "error": result.error})

    def set_response_settings(self, request: ApiRequest) -> ApiResponse:
        body = request.body if isinstance(request.body, dict) else {}
        changes: dict[str, Any] = {}
        if "mode" in body:
            if body["mode"] not in RESPONSE_MODES:
                return _bad("mode")
            changes["responses.mode"] = body["mode"]
        if "speak_reason" in body:
            if not isinstance(body["speak_reason"], bool):
                return _bad("speak_reason")
            changes["responses.speak_reason"] = body["speak_reason"]
        if not changes:
            return _bad("nothing")
        return self._update(changes) or self.responses(request)

    def set_response(self, request: ApiRequest) -> ApiResponse:
        body = request.body if isinstance(request.body, dict) else {}
        text = body.get("text")
        mode = body.get("mode")
        if text is not None and not (isinstance(text, str) or (isinstance(text, list) and all(isinstance(v, str) for v in text))):
            return _bad("text")
        if mode is not None and mode not in RESPONSE_MODES:
            return _bad("mode")
        errors = self.b.responses.set(request.params["language"], request.params["code"], text, mode)
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": errors})
        return self.responses(request)

    def restore_response(self, request: ApiRequest) -> ApiResponse:
        self.b.responses.restore(request.params["language"], request.params["code"])
        return self.responses(request)

    def preview_response(self, request: ApiRequest) -> ApiResponse:
        if self.b.output is None:
            return ApiResponse(409, {"error": "no_output"})
        self.b.output.preview_response(request.params["code"], request.params["language"])
        return ApiResponse(body={"ok": True})

    # --- Cues (RUN-3, RSP-3) -------------------------------------------------------------------------

    def _sounds(self) -> dict[str, list[str]]:
        return {"shipped": list(SHIPPED_SOUNDS), "user": self.b.user_sounds()}

    def cues(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        cues = [{"name": name, "enabled": None if name == "response" else bool(get(f"cues.{name}.enabled", True)),
                 "sound": str(get(f"cues.{name}.sound", "") or "")} for name in CUES]  # fmt: skip
        return ApiResponse(body={"volume": float(get("cues.volume", 0.5)), "cues": cues, "sounds": self._sounds()})

    def set_cue_volume(self, request: ApiRequest) -> ApiResponse:
        volume = (request.body or {}).get("volume") if isinstance(request.body, dict) else None
        if isinstance(volume, bool) or not isinstance(volume, (int, float)) or not 0.0 <= volume <= 1.0:
            return _bad("volume")
        return self._update({"cues.volume": round(float(volume), 2)}) or self.cues(request)

    def set_cue(self, request: ApiRequest) -> ApiResponse:
        name = request.params["name"]
        if name not in CUES:
            return ApiResponse(404, {"error": "no_cue"})
        body = request.body if isinstance(request.body, dict) else {}
        changes: dict[str, Any] = {}
        if "enabled" in body:
            if name == "response" or not isinstance(body["enabled"], bool):
                return _bad("enabled")  # the shared response cue has no switch (RSP-4)
            changes[f"cues.{name}.enabled"] = body["enabled"]
        if "sound" in body:
            sound = body["sound"]
            if sound not in SHIPPED_SOUNDS and sound not in self.b.user_sounds():
                return _bad("sound")
            changes[f"cues.{name}.sound"] = sound
        if not changes:
            return _bad("nothing")
        return self._update(changes) or self.cues(request)

    def preview_cue(self, request: ApiRequest) -> ApiResponse:
        name = request.params["name"]
        if name not in CUES or self.b.output is None:
            return ApiResponse(404, {"error": "no_cue"})
        sound = str(self.b.settings.get(f"cues.{name}.sound", "") or "chime")
        self.b.output.play_cue(sound)
        return ApiResponse(body={"ok": True})

    def upload_sound(self, request: ApiRequest) -> ApiResponse:
        name = _field(request, "name", str)
        data = _field(request, "data", str)
        if not name or not data or len(data) > MAX_UPLOAD or self.b.save_user_sound is None:
            return _bad("sound")
        try:
            raw = base64.b64decode(data, validate=True)
            saved = self.b.save_user_sound(name, raw)
        except (binascii.Error, ValueError) as exc:
            return ApiResponse(400, {"error": "bad_sound", "details": [str(exc)]})
        return ApiResponse(body={"saved": saved, "sounds": self._sounds()})
