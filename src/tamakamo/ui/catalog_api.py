# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the Components and Languages pages (section 6.2, 6.7; DL-2 ... DL-6, DL-12, INS-4, INS-5,
LNG-1 ... LNG-6, LNG-9, LNG-13).

Nothing downloads before the user confirms the final list (DL-2): ``plan`` only describes it and
``install`` is the "Download" button. Languages are offered only where the catalog has what they need
(LNG-2); removing a language that commands use disables them after confirmation (LNG-5).
"""

from pathlib import Path
from typing import Any

from tamakamo.contracts.components import ComponentInfo, PlanInfo
from tamakamo.core.languages import language_scripts, voices_to_assign
from tamakamo.core.paths import is_latin_path
from tamakamo.ui.api import UiApi, _bad, _field
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

LISTENING_KINDS = ("vad", "wake_embedding", "wake_kws")
COMPONENT_ACTIONS = ("pause", "resume", "cancel", "verify")


def component_json(c: ComponentInfo) -> dict[str, Any]:
    return {"id": c.id, "kind": c.kind, "engine": c.engine, "languages": list(c.languages), "download_bytes": c.download_bytes,
            "installed_bytes": c.installed_bytes, "licence_class": c.licence_class, "licence_spdx": c.licence_spdx,
            "licence_source": c.licence_source, "verified": c.verified, "recommended": c.recommended, "obsolete": c.obsolete,
            "needs_confirmation": c.needs_confirmation, "available": c.available, "hosts": list(c.hosts), "state": c.state,
            "error": c.error, "grammar": c.grammar, "note": c.note}  # fmt: skip


def plan_json(plan: PlanInfo, infos: dict[str, ComponentInfo]) -> dict[str, Any]:
    return {"ok": plan.ok, "reason": plan.reason, "download_bytes": plan.download_bytes, "needed_bytes": plan.needed_bytes,
            "free_bytes": plan.free_bytes, "needs_confirmation": list(plan.needs_confirmation),
            "items": [component_json(infos[cid]) for cid in plan.component_ids if cid in infos]}  # fmt: skip


def _pick(candidates: list[ComponentInfo]) -> ComponentInfo | None:
    """The component to propose: recommended first, then verified, never one needing its own confirmation."""
    usable = [c for c in candidates if c.available and not c.obsolete and not c.needs_confirmation]
    usable.sort(key=lambda c: (not c.recommended, not c.verified, c.download_bytes))
    return usable[0] if usable else None


def needed_components(infos: list[ComponentInfo], command: str, data: list[str], output: list[str],
                      voices: dict[str, str]) -> list[str]:  # fmt: skip
    """LNG-4: what the language profile still lacks: a grammar-capable command recogniser, a data
    recogniser for the data languages, a voice per output language, VAD and wake models."""
    installed = [c for c in infos if c.state == "installed"]
    wanted: list[str] = []

    def add(component: ComponentInfo | None) -> None:
        if component is not None and component.id not in wanted:
            wanted.append(component.id)

    commands = [c for c in infos if c.kind == "command_recognizer" and c.grammar and command in c.languages]
    if not any(c.state == "installed" for c in commands):
        add(_pick(commands))
    recognisers = [c for c in infos if c.kind == "data_recognizer"]
    if data and not any(set(data) <= set(c.languages) for c in installed if c.kind == "data_recognizer"):
        add(_pick([c for c in recognisers if set(data) <= set(c.languages)]) or _pick(recognisers))
    for language in output:
        chosen = voices.get(language)
        options = [c for c in infos if c.kind == "voice" and language in c.languages]
        if chosen and any(c.id == chosen and c.state != "installed" for c in options):
            add(next(c for c in options if c.id == chosen))
        elif not chosen and not any(c.state == "installed" for c in options):
            add(_pick(options))
    for kind in LISTENING_KINDS:
        of_kind = [c for c in infos if c.kind == kind]
        if of_kind and not any(c.state == "installed" for c in of_kind):
            add(_pick(of_kind))
    return wanted


class CatalogApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/components", self.components),
            ("POST", "/api/components/plan", self.plan),
            ("POST", "/api/components/install", self.install),
            ("PUT", "/api/components/models_dir", self.set_models_dir),
            ("POST", "/api/components/{component_id}/{action}", self.component_action),
            ("DELETE", "/api/components/{component_id}", self.delete_component),
            ("GET", "/api/languages", self.languages),
            ("PUT", "/api/languages", self.set_languages),
            ("POST", "/api/languages/voices/{voice}/preview", self.preview_voice),
        ]

    def _admin(self) -> Any:
        if self.b.components is None:
            raise RuntimeError("components not wired")
        return self.b.components

    def _infos(self) -> dict[str, ComponentInfo]:
        return {c.id: c for c in self._admin().components()}

    def _name(self, code: str) -> str:
        text = self.b.text(f"language.name.{code}", self.api.language())
        return code if text == f"language.name.{code}" else text

    # --- Components (section 6.2) ------------------------------------------------------------------------

    def components(self, _: ApiRequest) -> ApiResponse:
        admin = self._admin()
        folder = admin.models_dir()
        setting = str(self.b.settings.get("components.models_dir", "") or "")
        return ApiResponse(body={
            "models_dir": folder, "setting": setting, "latin": is_latin_path(Path(folder)),
            "free_bytes": admin.plan([], []).free_bytes,
            "components": [component_json(c) for c in admin.components()],
        })  # fmt: skip

    def _ids(self, request: ApiRequest, name: str) -> list[str] | None:
        value = request.body.get(name, []) if isinstance(request.body, dict) else None
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value) or len(value) > 200:
            return None
        return value

    def plan(self, request: ApiRequest) -> ApiResponse:
        ids, confirmed = self._ids(request, "ids"), self._ids(request, "confirmed")
        if ids is None or confirmed is None:
            return _bad("ids")
        return ApiResponse(body=plan_json(self._admin().plan(ids, confirmed), self._infos()))

    def install(self, request: ApiRequest) -> ApiResponse:
        ids, confirmed = self._ids(request, "ids"), self._ids(request, "confirmed")
        if not ids or confirmed is None:
            return _bad("ids")
        return ApiResponse(body=plan_json(self._admin().install(ids, confirmed), self._infos()))

    def component_action(self, request: ApiRequest) -> ApiResponse:
        cid, action = request.params["component_id"], request.params["action"]
        if action not in COMPONENT_ACTIONS or cid not in self._infos():
            return ApiResponse(404, {"error": "no_component"})
        result = getattr(self._admin(), action)(cid)
        return ApiResponse(body={"state": result if isinstance(result, str) else self._infos()[cid].state})

    def delete_component(self, request: ApiRequest) -> ApiResponse:
        cid = request.params["component_id"]
        info = self._infos().get(cid)
        if info is None:
            return ApiResponse(404, {"error": "no_component"})
        effect = self.b.text("confirm.component_delete", self.api.language()).replace("{component}", cid)
        refused = self.api.confirmations.check(request, f"component.delete:{cid}", effect)
        if refused is not None:
            return refused
        self._admin().delete(cid)
        return ApiResponse(body={"state": "not_installed"})

    def set_models_dir(self, request: ApiRequest) -> ApiResponse:
        """INS-4, INS-5: an absolute, Latin-only path; the app uses it from its next start."""
        path = (_field(request, "path", str) or "").strip()
        if not path or len(path) > 240 or not Path(path).is_absolute():
            return _bad("path")
        if not is_latin_path(Path(path)):
            return ApiResponse(400, {"error": "not_latin"})
        errors = self.b.update_settings({"components.models_dir": path})
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": [str(e) for e in errors]})
        return ApiResponse(body={"setting": path, "restart_needed": True})

    # --- Languages (section 6.7, LNG-1 ... LNG-6, LNG-13) ------------------------------------------------

    def _options(self, infos: list[ComponentInfo]) -> dict[str, list[dict[str, Any]]]:
        def collect(match: Any) -> list[dict[str, Any]]:
            found: dict[str, list[ComponentInfo]] = {}
            for c in infos:
                if match(c):
                    for language in c.languages:
                        found.setdefault(language, []).append(c)
            return [{"code": code, "name": self._name(code), "verified": any(c.verified for c in cs),
                     "installed": any(c.state == "installed" for c in cs)} for code, cs in sorted(found.items())]  # fmt: skip

        command = collect(lambda c: c.kind == "command_recognizer" and c.grammar)
        local = set(self.b.local_languages("command_recognizer"))
        for option in command:
            option["installed"] = option["installed"] or option["code"] in local
        known = {o["code"] for o in command}
        for code in sorted(local - known):  # installed outside the catalog (development): offered, not verified
            command.append({"code": code, "name": self._name(code), "verified": False, "installed": True})
        command.sort(key=lambda o: o["code"])
        return {
            "command": command,
            "data": collect(lambda c: c.kind == "data_recognizer"),
            "output": collect(lambda c: c.kind == "voice"),
        }

    def languages(self, _: ApiRequest) -> ApiResponse:
        get = self.b.settings.get
        infos = self._admin().components()
        by_id = {c.id: c for c in infos}
        command = str(get("languages.command", "en"))
        data = list(get("languages.data", ["en"]) or [])
        output = list(get("languages.output", ["en"]) or [])
        voices = dict(get("output.voices", {}) or {})
        missing = needed_components(infos, command, data, output, voices)
        voice_options = {
            language: [{"id": c.id, "installed": c.state == "installed", "verified": c.verified, "recommended": c.recommended,
                        "licence_class": c.licence_class} for c in infos if c.kind == "voice" and language in c.languages]
            for language in output
        }  # fmt: skip
        return ApiResponse(body={
            "command": command, "data": data, "output": output, "voices": voices,
            "script_voices": dict(get("languages.script_voices", {}) or {}),
            "options": self._options(infos), "voice_options": voice_options,
            "scripts": {language: sorted(language_scripts(language)) for language in output},
            "names": {code: self._name(code) for code in {command, *data, *output}},
            "missing": [component_json(by_id[cid]) for cid in missing],
            "shipped": self.b.shipped_sets(),
            "missing_bytes": sum(by_id[cid].download_bytes for cid in missing),
        })  # fmt: skip

    def set_languages(self, request: ApiRequest) -> ApiResponse:
        body = request.body if isinstance(request.body, dict) else {}
        get = self.b.settings.get
        options = self._options(self._admin().components())
        codes = {kind: {o["code"] for o in opts} for kind, opts in options.items()}
        changes: dict[str, Any] = {}
        if "command" in body:
            if body["command"] not in codes["command"]:
                return _bad("command")
            changes["languages.command"] = body["command"]
        for kind in ("data", "output"):
            if kind in body:
                value = body[kind]
                if not isinstance(value, list) or not value or len(set(value)) != len(value) or not set(value) <= codes[kind]:
                    return _bad(kind)
                changes[f"languages.{kind}"] = value
        output = changes.get("languages.output", list(get("languages.output", ["en"]) or []))
        if "voices" in body:
            voices = body["voices"]
            infos = {c.id: c for c in self._admin().components()}
            if not isinstance(voices, dict) or any(
                not isinstance(v, str) or v not in infos or lang not in infos[v].languages or infos[v].kind != "voice"
                for lang, v in voices.items()
            ):
                return _bad("voices")
            changes["output.voices"] = {**dict(get("output.voices", {}) or {}), **voices}
        if "script_voices" in body:
            script_voices = body["script_voices"]
            if not isinstance(script_voices, dict) or any(
                lang not in output or script not in language_scripts(lang) for script, lang in script_voices.items()
            ):
                return _bad("script_voices")
            changes["languages.script_voices"] = script_voices
        if not changes:
            return _bad("nothing")
        chosen = dict(changes.get("output.voices", get("output.voices", {}) or {}))
        assigned = voices_to_assign(self._admin().components(), output, chosen)
        if assigned:  # LNG-6: an added output language takes an installed voice at once
            changes["output.voices"] = {**chosen, **assigned}
        users: list[tuple[str, str]] = []
        for kind in ("data", "output"):
            before = list(get(f"languages.{kind}", []) or [])
            after = changes.get(f"languages.{kind}", before)
            for language in [code for code in before if code not in after]:
                users += [u for u in self.b.commands_using(language, kind) if u not in users]
        if users:
            names = ", ".join(title for _, title in users)
            effect = self.b.text("confirm.language_remove", self.api.language()).replace("{commands}", names)
            refused = self.api.confirmations.check(request, "languages:" + repr(sorted(changes.items(), key=str)), effect)
            if refused is not None:
                return refused
            self.b.disable_commands([cid for cid, _ in users])  # LNG-5: disabled, not deleted
        errors = self.b.update_settings(changes)
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": [str(e) for e in errors]})
        return self.languages(request)

    def preview_voice(self, request: ApiRequest) -> ApiResponse:
        voice = request.params["voice"]
        language = _field(request, "language", str)
        info = self._infos().get(voice)
        if info is None or info.kind != "voice" or info.state != "installed" or language not in info.languages:
            return ApiResponse(404, {"error": "no_voice"})
        if self.b.output is None:
            return ApiResponse(409, {"error": "no_output"})
        self.b.output.preview_voice(voice, language)
        return ApiResponse(body={"ok": True})
