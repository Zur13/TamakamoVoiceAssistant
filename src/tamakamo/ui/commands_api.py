# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the Commands page and the Translate wizard (CMD-1 ... CMD-4, CMD-6, CMD-7, CMD-17).

Deleting a command, enabling or saving past 100 enabled commands, and restoring built-ins over the
user's own phrases take two steps (SEC-4, CMD-1, CMD-17). Tests never run a command (CMD-4).
"""

from dataclasses import asdict
from typing import Any

from tamakamo.contracts.commands import CommandSaveResult, PhraseMatch
from tamakamo.ui.api import UiApi, _bad, _field
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

NEW_TYPES = ("llm.answer", "llm.translate", "llm.explain", "core.echo", "script.run")
"""Action types a new command may take on this page."""


def _result(result: CommandSaveResult) -> dict[str, Any]:
    return {"ok": result.ok, "command_id": result.command_id, "errors": list(result.errors),
            "findings": [asdict(f) for f in result.findings], "needs_confirmation": result.needs_confirmation,
            "detail": list(result.detail)}  # fmt: skip


def _match(match: PhraseMatch) -> dict[str, Any]:
    return asdict(match)


class CommandsApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/commands", self.listing),
            ("POST", "/api/commands/check", self.check),
            ("POST", "/api/commands/save", self.save),
            ("POST", "/api/commands/restore", self.restore),
            ("POST", "/api/commands/test/text", self.test_text),
            ("POST", "/api/commands/test/voice", self.test_voice),
            ("POST", "/api/commands/translate/drafts", self.translate_drafts),
            ("POST", "/api/commands/suggest", self.suggest),
            ("PUT", "/api/commands/{command_id}/enabled", self.set_enabled),
            ("DELETE", "/api/commands/{command_id}", self.delete),
        ]

    def _editor(self) -> Any:
        if self.b.commands_editor is None:
            raise RuntimeError("commands editor not wired")
        return self.b.commands_editor

    def _text(self, key: str, **values: Any) -> str:
        text = self.b.text(key, self.api.language())
        for name, value in values.items():
            text = text.replace("{" + name + "}", str(value))
        return text

    def listing(self, _: ApiRequest) -> ApiResponse:
        body = dict(self._editor().listing())
        get = self.b.settings.get
        body["types"] = list(NEW_TYPES)
        body["data_languages"] = list(get("languages.data", ["en"]) or [])
        body["output_languages"] = list(get("languages.output", ["en"]) or [])
        body["voice_test"] = self.b.input is not None
        return ApiResponse(body=body)

    def _record(self, request: ApiRequest) -> dict[str, Any] | None:
        record = request.body.get("record") if isinstance(request.body, dict) else None
        return record if isinstance(record, dict) else None

    def suggest(self, request: ApiRequest) -> ApiResponse:
        """LNG-11: phrases the LLM proposes for the command language; each passes CMD-3 here, and only
        the user's save applies one."""
        record = self._record(request)
        if record is None:
            return _bad("record")
        editor = self._editor()
        language = str(editor.listing()["language"])
        source, texts = editor.suggestion_source(record)
        llm = self.b.llm_admin
        if not texts:
            return ApiResponse(body={"language": language, "suggestions": [], "error": "no_source"})
        if llm is None:
            return ApiResponse(body={"language": language, "suggestions": [], "error": "llm_unavailable"})
        result = llm.suggest({f"p{i}": text for i, text in enumerate(texts)}, source, language, "phrases")
        suggestions, seen = [], set()
        for key in sorted(result.texts, key=lambda k: int(k[1:]) if k[1:].isdigit() else 0):
            phrase = result.texts[key]
            if phrase.lower() in seen:
                continue
            seen.add(phrase.lower())
            draft = {**record, "phrases": {**(record.get("phrases") or {}), language: [phrase]}}
            _, findings = editor.check(draft)
            index = int(key[1:]) if key[1:].isdigit() and int(key[1:]) < len(texts) else 0
            suggestions.append({"phrase": phrase, "source": texts[index], "refused": any(f.level == "error" for f in findings),
                                "findings": [asdict(f) for f in findings]})  # fmt: skip
        return ApiResponse(body={"language": language, "suggestions": suggestions, "error": result.error})

    def check(self, request: ApiRequest) -> ApiResponse:
        record = self._record(request)
        if record is None:
            return _bad("record")
        errors, findings = self._editor().check(record)
        return ApiResponse(body={"errors": errors, "findings": [asdict(f) for f in findings], "ready": self._editor().ready(record)})

    def save(self, request: ApiRequest) -> ApiResponse:
        record = self._record(request)
        original = request.body.get("original_id") if isinstance(request.body, dict) else None
        if record is None or not (original is None or isinstance(original, str)):
            return _bad("record")
        if not original and record.get("action", {}).get("type") not in NEW_TYPES:
            return _bad("action")
        result = self._editor().save(record, original or None, allow_many=False)
        if result.needs_confirmation == "too_many":
            effect = self._text("confirm.commands_many", limit=100)
            refused = self.api.confirmations.check(request, f"commands.save:{record.get('id')}:{original}", effect)
            if refused is not None:
                return refused
            result = self._editor().save(record, original or None, allow_many=True)
        body = _result(result)
        if result.ok:  # CMD-7: saved, but maybe not ready; the page says what is missing
            body["ready"] = next((c["ready"] for c in self._editor().listing()["commands"]
                                  if c["record"].get("id") == result.command_id), None)  # fmt: skip
        return ApiResponse(200 if result.ok else 422, body)

    def set_enabled(self, request: ApiRequest) -> ApiResponse:
        enabled = _field(request, "enabled", bool)
        if enabled is None:
            return _bad("enabled")
        cid = request.params["command_id"]
        result = self._editor().set_enabled(cid, enabled)
        if result.needs_confirmation == "too_many":
            refused = self.api.confirmations.check(request, f"commands.enable:{cid}", self._text("confirm.commands_many", limit=100))
            if refused is not None:
                return refused
            result = self._editor().set_enabled(cid, enabled, allow_many=True)
        return ApiResponse(200 if result.ok else 422, _result(result))

    def delete(self, request: ApiRequest) -> ApiResponse:
        cid = request.params["command_id"]
        listing = self._editor().listing()
        record = next((c["record"] for c in listing["commands"] if c["record"].get("id") == cid), None)
        if record is None or record.get("builtin"):
            return ApiResponse(409 if record else 404, {"error": "builtin" if record else "no_command"})
        effect = self._text("confirm.command_delete", command=record.get("title") or cid)
        refused = self.api.confirmations.check(request, f"commands.delete:{cid}", effect)
        if refused is not None:
            return refused
        return ApiResponse(body={"ok": self._editor().delete(cid)})

    def restore(self, request: ApiRequest) -> ApiResponse:
        result = self._editor().restore_builtins(False)
        if result.needs_confirmation == "replace_phrases":
            effect = self._text("confirm.restore_builtins", commands=", ".join(result.detail))
            refused = self.api.confirmations.check(request, "commands.restore", effect)
            if refused is not None:
                return refused
            result = self._editor().restore_builtins(True)
        return ApiResponse(200 if result.ok else 422, _result(result))

    def test_text(self, request: ApiRequest) -> ApiResponse:
        text = _field(request, "text", str)
        if not text or len(text) > 200:
            return _bad("text")
        return ApiResponse(body=_match(self._editor().match(text)))

    def test_voice(self, _: ApiRequest) -> ApiResponse:
        if self.b.input is None:
            return ApiResponse(409, {"error": "not_configured", "missing": self.b.missing()})
        heard = self.b.input.test_command()
        body: dict[str, Any] = {"heard": heard.heard, "confidence": round(heard.confidence, 2), "reason": heard.reason}
        if heard.reason is None or heard.heard:
            body.update(_match(self._editor().match(heard.phrase or heard.heard, heard.command_id)))
            body["command_id"] = heard.command_id  # only what the recogniser accepted counts
        return ApiResponse(body=body)

    def translate_drafts(self, request: ApiRequest) -> ApiResponse:
        source, target = _field(request, "from", str), _field(request, "to", str)
        reverse, explain = bool(_field(request, "reverse", bool)), bool(_field(request, "explain", bool))
        if not source or not target or source == target:
            return _bad("languages")
        drafts = self._editor().translate_drafts(source, target, reverse, explain)
        out = []
        for draft in drafts:
            errors, findings = self._editor().check(draft)
            out.append({"record": draft, "errors": errors, "findings": [asdict(f) for f in findings],
                        "ready": self._editor().ready(draft)})  # fmt: skip
        return ApiResponse(body={"drafts": out})
