# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the script registry on the Commands page (CMD-11 ... CMD-15, SEC-4).

Registering a script, changing a registered one, confirming a changed file again and removing one take
two steps: the server describes the effect (the full command line, how the data arrives and the file's
checksum) and acts only on the confirmed call. A confirmation is bound to exactly what it showed, so a
file changed between the two steps is asked about again.
"""

import json
from dataclasses import asdict
from typing import Any

from tamakamo.contracts.commands import ScriptDraft, ScriptInfo
from tamakamo.ui.api import UiApi, _bad
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

SCRIPT_TYPES = (".ps1", ".cmd", ".bat", ".py", ".exe")


def _info(script: ScriptInfo) -> dict[str, Any]:
    body = asdict(script)
    body["args"] = list(script.args)
    body["command_line"] = list(script.command_line)
    body["used_by"] = list(script.used_by)
    return body


def _shown(line: tuple[str, ...]) -> str:
    """The command line as the confirmation shows it: every part quoted when it holds a space."""
    return " ".join(f'"{part}"' if " " in part or not part else part for part in line)


class ScriptsApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/scripts", self.listing),
            ("POST", "/api/scripts/save", self.save),
            ("POST", "/api/scripts/{script_id}/confirm", self.confirm_again),
            ("DELETE", "/api/scripts/{script_id}", self.delete),
        ]

    def _admin(self) -> Any:
        if self.b.scripts_admin is None:
            raise RuntimeError("scripts admin not wired")
        return self.b.scripts_admin

    def _text(self, key: str, **values: Any) -> str:
        text = self.b.text(key, self.api.language())
        for name, value in values.items():
            text = text.replace("{" + name + "}", str(value))
        return text

    def _body(self) -> dict[str, Any]:
        return {"scripts": [_info(s) for s in self._admin().listing()], "types": list(SCRIPT_TYPES)}

    def listing(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body=self._body())

    def _confirmed_save(self, request: ApiRequest, draft: ScriptDraft, original_id: str | None, key: str) -> ApiResponse:
        if draft.errors:
            return ApiResponse(422, {"errors": list(draft.errors)})
        record = draft.record
        effect = self._text(
            key, title=record.get("title", ""), command_line=_shown(draft.command_line),
            data_via=self._text(f"ui.scripts.data_via.{record.get('data_via', 'stdin')}"),
            sha256=(draft.sha256 or "")[:16],
        )  # fmt: skip
        operation = "scripts.save:" + json.dumps([original_id, record, draft.sha256], sort_keys=True, ensure_ascii=False)
        refused = self.api.confirmations.check(request, operation, effect)
        if refused is not None:
            refused.body["command_line"] = list(draft.command_line)
            refused.body["sha256"] = draft.sha256
            return refused
        errors = self._admin().save(draft, original_id)
        if errors:
            return ApiResponse(409 if "file_changed" in errors else 422, {"errors": list(errors)})
        return ApiResponse(body=self._body())

    def save(self, request: ApiRequest) -> ApiResponse:
        """Register a script or change a registered one (CMD-11)."""
        body = request.body if isinstance(request.body, dict) else {}
        script = body.get("script")
        original = body.get("original_id") or None
        if not isinstance(script, dict) or not (original is None or isinstance(original, str)):
            return _bad("script")
        draft = self._admin().prepare(script, original)
        return self._confirmed_save(request, draft, original, "confirm.script_register")

    def confirm_again(self, request: ApiRequest) -> ApiResponse:
        """CMD-15: the file changed since its confirmation; the user confirms it as it is now."""
        script_id = request.params["script_id"]
        current = next((s for s in self._admin().listing() if s.id == script_id), None)
        if current is None:
            return ApiResponse(404, {"error": "no_script"})
        fields = {"title": current.title, "path": current.path, "args": list(current.args), "cwd": current.cwd,
                  "timeout_s": current.timeout_s, "data_via": current.data_via, "output": current.output,
                  "output_language": current.output_language}  # fmt: skip
        draft = self._admin().prepare(fields, script_id)
        return self._confirmed_save(request, draft, script_id, "confirm.script_changed")

    def delete(self, request: ApiRequest) -> ApiResponse:
        script_id = request.params["script_id"]
        current = next((s for s in self._admin().listing() if s.id == script_id), None)
        if current is None:
            return ApiResponse(404, {"error": "no_script"})
        if current.used_by:
            effect = self._text("confirm.script_delete_used", title=current.title, commands=", ".join(current.used_by))
        else:
            effect = self._text("confirm.script_delete", title=current.title)
        refused = self.api.confirmations.check(request, f"scripts.delete:{script_id}", effect)
        if refused is not None:
            return refused
        if not self._admin().delete(script_id):
            return ApiResponse(409, {"error": "not_deleted"})
        return ApiResponse(body=self._body())
