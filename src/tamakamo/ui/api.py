# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the main screen and the General page (architecture 5.5, RUN-12, HIS-8, LNG-10, INS-9).

``app`` hands in the admin ports and a few callables (``UiBackends``); ``ui`` imports no other module.
Dangerous operations take two steps (SEC-4): the first call answers 409 with the effect in the
interface language and a confirmation id; only a repeated call carrying that id acts.
"""

import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tamakamo.contracts.common import DeviceStatus
from tamakamo.contracts.core import EventBus, Settings
from tamakamo.contracts.events import RequestCancel
from tamakamo.contracts.history import HistoryAdmin, HistoryEntry
from tamakamo.contracts.input import InputAdmin
from tamakamo.contracts.output import OutputAdmin
from tamakamo.contracts.platform import AudioDeviceInfo, Autostart
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

CONFIRM_TTL_S = 120.0
HISTORY_PAGE = 30
UI_LANGUAGES = ("en", "ru")  # LNG-10: interface languages of v1
WINDOWS_STARTUP_SETTINGS = "ms-settings:startupapps"


@dataclass
class UiBackends:
    bus: EventBus
    settings: Settings
    update_settings: Callable[[Mapping[str, Any]], list[Any]]
    """Validated write of dotted settings paths; returns the errors (nothing changes on errors)."""
    strings: Callable[[str], dict[str, str]]
    """All interface strings of a language, English filling the gaps."""
    text: Callable[[str, str], str]
    """(key, language) -> one interface string."""
    app_state: Callable[[], str]
    missing: Callable[[], list[str]]
    """FRS-12: component kinds missing for listening; empty when the minimum is there."""
    input: InputAdmin | None = None
    output: OutputAdmin | None = None
    commands: Any = None
    """``CommandsAdmin``, or None before the commands module starts."""
    command_list: Callable[[], list[tuple[str, str]]] = lambda: []
    """Enabled commands (id, title) for the text box (ARC-9)."""
    submit_text: Callable[[str, str | None, str | None], str] | None = None
    history: HistoryAdmin | None = None
    autostart: Autostart | None = None
    open_uri: Callable[[str], None] = lambda uri: None
    audio_devices: Callable[[], list[AudioDeviceInfo]] = lambda: []
    echo_device: Callable[[], dict[str, Any]] | None = None
    """RUN-11: echo cancellation for the output device in use (name, choice, automatic, on)."""
    other_audio_error: Callable[[], str | None] = lambda: None
    hotkey_binding: Callable[[str], str | None] | None = None
    """The combination working now for an action, None while inactive."""
    bind_hotkey: Callable[[str, str], str | None] | None = None
    """Register a combination; the refusal reason, or None (FRS-15)."""
    log_tail: Callable[[int], list[dict[str, Any]]] = lambda limit: []
    system_check: Callable[[], dict[str, Any]] = lambda: {"items": []}
    diagnostics: Callable[[], tuple[str, bytes]] | None = None
    """(file name, zip) without audio, history or request text (NFR-6)."""
    about: Callable[[], dict[str, Any]] = lambda: {}
    llm_admin: Any = None
    """``LlmAdmin``, or None when the LLM module is not wired."""
    responses: Any = None
    """``ResponseAdmin``."""
    user_sounds: Callable[[], list[str]] = lambda: []
    """File names of the user's cue sounds (``sounds`` in the settings folder)."""
    save_user_sound: Callable[[str, bytes], str] | None = None
    """Check and keep a user WAV as a cue sound; returns its file name, raises ``ValueError``."""
    components: Any = None
    """``ComponentsAdmin``."""
    commands_using: Callable[[str, str], list[tuple[str, str]]] = lambda language, kind: []
    """Enabled commands (id, title) using the language as their ``kind`` ("data" or "output") language (LNG-5)."""
    disable_commands: Callable[[list[str]], Any] = lambda ids: None
    commands_editor: Any = None
    """``CommandsEditor``."""
    scripts_admin: Any = None
    """``ScriptsAdmin``: the script registry on the Commands page (CMD-11, CMD-15)."""
    wizard: Any = None
    """``WizardProgress`` (``core.wizard``)."""
    pipeline_capabilities: tuple[str, ...] = ("wake_samples", "closed_command_list", "data_recording")
    local_languages: Callable[[str], list[str]] = lambda kind: []
    """Languages whose model of this kind the app finds installed, also outside the catalog (a model
    folder given at start in development); offered like catalog languages."""
    shipped_sets: Callable[[], dict[str, list[str]]] = lambda: {"commands": [], "responses": []}
    """Languages with shipped built-in phrases and with shipped responses (FRS-4, LNG-12)."""


def device_json(status: DeviceStatus | None) -> dict[str, Any] | None:
    if status is None:
        return None
    return {"name": status.name, "follows_default": status.follows_default, "missing": status.missing}


def entry_json(entry: HistoryEntry) -> dict[str, Any]:
    """One exchange for the chat; every text is inserted by the page as text, never as HTML."""
    answer = entry.answer
    return {
        "id": entry.id,
        "t": entry.t,
        "t_answer": entry.t_answer,
        "source": entry.source,
        "command_id": entry.command_id,
        "title": entry.title,
        "phrase": entry.phrase,
        "data": entry.data.text if entry.data else None,
        "answer": [{"language": s.language, "text": s.text} for s in answer.segments] if answer else [],
        "standard": answer.standard if answer else None,
        "status": entry.status,
        "stopped_at": entry.stopped_at,
        "error": entry.error.code if entry.error else None,
        "background": entry.background,
        "answer_deleted": entry.answer_deleted,
    }


class Confirmations:
    """Two-step confirmation (SEC-4): an id is bound to one operation and used once."""

    def __init__(self, ttl_s: float = CONFIRM_TTL_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl_s
        self._clock = clock
        self._pending: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def check(self, request: ApiRequest, operation: str, effect: str) -> ApiResponse | None:
        """None: confirmed, go on. Otherwise the 409 answer that asks for confirmation."""
        now = self._clock()
        with self._lock:
            self._pending = {k: v for k, v in self._pending.items() if now - v[1] < self._ttl}
            if request.confirm:
                pending = self._pending.pop(request.confirm, None)
                if pending is not None and pending[0] == operation:
                    return None
            confirm_id = secrets.token_urlsafe(16)
            self._pending[confirm_id] = (operation, now)
        return ApiResponse(409, {"confirm": confirm_id, "effect": effect})


class UiApi:
    def __init__(self, backends: UiBackends) -> None:
        self.b = backends
        self.confirmations = Confirmations()

    def language(self) -> str:
        language = str(self.b.settings.get("ui.language", "en"))
        return language if language in UI_LANGUAGES else "en"

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/state", self.state),
            ("POST", "/api/cancel", self.cancel),
            ("POST", "/api/listening", self.listening),
            ("GET", "/api/audio/status", self.audio_status),
            ("GET", "/api/tasks", self.tasks),
            ("POST", "/api/tasks/{task_id}/stop", self.stop_task),
            ("GET", "/api/history", self.history_page),
            ("GET", "/api/history/search", self.history_search),
            ("POST", "/api/history/clear", self.history_clear),
            ("POST", "/api/history/new_dialog", self.history_new_dialog),
            ("POST", "/api/history/export", self.history_export),
            ("DELETE", "/api/history/{entry_id}", self.history_delete),
            ("GET", "/api/commands/list", self.commands_list),
            ("POST", "/api/text", self.text_request),
            ("GET", "/api/locales", self.locales),
            ("GET", "/api/general", self.general),
            ("PUT", "/api/general", self.set_general),
            ("GET", "/api/autostart", self.autostart),
            ("PUT", "/api/autostart", self.set_autostart),
            ("POST", "/api/autostart/windows_settings", self.open_startup_settings),
        ]

    # --- state and controls ------------------------------------------------------------------------

    def devices(self) -> dict[str, Any]:
        return {
            "input": device_json(self.b.input.device()) if self.b.input else None,
            "output": device_json(self.b.output.device()) if self.b.output else None,
        }

    def paused(self) -> bool:
        return bool(getattr(self.b.input, "paused", False)) if self.b.input else False

    def state(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body={
            "state": self.b.app_state(),
            "paused": self.paused(),
            "configured": self.b.input is not None,
            "missing": self.b.missing(),
            "language": self.language(),
            "devices": self.devices(),
            "text_input": self.b.submit_text is not None,
            "wizard_done": self.b.wizard.done if self.b.wizard is not None else True,
        })  # fmt: skip

    def cancel(self, _: ApiRequest) -> ApiResponse:
        self.b.bus.publish(RequestCancel("ui"))
        return ApiResponse(body={"ok": True})

    def listening(self, request: ApiRequest) -> ApiResponse:
        paused = _field(request, "paused", bool)
        if paused is None:
            return _bad("paused")
        if self.b.input is None:
            return ApiResponse(409, {"error": "not_configured"})
        self.b.input.set_paused(paused)
        return ApiResponse(body={"paused": paused})

    def audio_status(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body=self.devices())

    def task_list(self) -> list[dict[str, Any]]:
        if self.b.commands is None:
            return []
        return [{"task_id": t.task_id, "command_id": t.command_id, "title": t.title, "started_at": t.started_at,
                 "output": list(t.output[-3:])} for t in self.b.commands.tasks()]  # fmt: skip

    def tasks(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body={"tasks": self.task_list()})

    def stop_task(self, request: ApiRequest) -> ApiResponse:
        if self.b.commands is None:
            return ApiResponse(404, {"error": "no_task"})
        self.b.commands.stop_task(request.params["task_id"])
        return ApiResponse(body={"ok": True})

    # --- history (section 4.5, HIS-8, AC-13) --------------------------------------------------------

    def _history(self) -> HistoryAdmin:
        if self.b.history is None:
            raise RuntimeError("history not started")
        return self.b.history

    def history_page(self, request: ApiRequest) -> ApiResponse:
        history = self._history()
        limit = _int(request.query.get("limit"), HISTORY_PAGE, 1, 200)
        entries = history.page(request.query.get("before") or None, limit)
        boundaries = [{"t": t, "before": following} for t, following in history.boundaries()]
        return ApiResponse(body={"entries": [entry_json(e) for e in entries], "boundaries": boundaries})

    def history_search(self, request: ApiRequest) -> ApiResponse:
        found = self._history().search(request.query.get("q", ""))
        return ApiResponse(body={"entries": [entry_json(e) for e in found[-200:]]})

    def history_delete(self, request: ApiRequest) -> ApiResponse:
        history = self._history()
        entry_id = request.params["entry_id"]
        part = request.query.get("part", "request")
        if part not in ("request", "answer"):
            return _bad("part")
        if history.entry(entry_id) is None:
            return ApiResponse(404, {"error": "no_entry"})
        effect = self.b.text(f"confirm.history_delete_{part}", self.language())
        refused = self.confirmations.check(request, f"history.delete:{entry_id}:{part}", effect)
        if refused is not None:
            return refused
        history.delete(entry_id, part)  # type: ignore[arg-type]
        return ApiResponse(body={"ok": True})

    def history_clear(self, request: ApiRequest) -> ApiResponse:
        history = self._history()
        count = len(history.page(None, 1_000_000))
        effect = self.b.text("confirm.history_clear", self.language()).replace("{count}", str(count))
        refused = self.confirmations.check(request, "history.clear", effect)
        if refused is not None:
            return refused
        history.clear()
        return ApiResponse(body={"ok": True})

    def history_new_dialog(self, _: ApiRequest) -> ApiResponse:
        self._history().new_dialog()
        return ApiResponse(body={"ok": True})

    def history_export(self, request: ApiRequest) -> ApiResponse:
        ids = request.body.get("ids") if isinstance(request.body, dict) else None
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or not ids:
            return _bad("ids")
        text = self._history().export(ids)
        return ApiResponse(text=text, filename="tamakamo-history.txt")

    # --- text input (ARC-9) --------------------------------------------------------------------------

    def commands_list(self, _: ApiRequest) -> ApiResponse:
        return ApiResponse(body={"commands": [{"id": cid, "title": title} for cid, title in self.b.command_list()]})

    def text_request(self, request: ApiRequest) -> ApiResponse:
        if self.b.submit_text is None:
            return ApiResponse(409, {"error": "not_available"})
        command_id = _field(request, "command_id", str)
        text = _field(request, "text", str)
        if not command_id or command_id not in {cid for cid, _ in self.b.command_list()}:
            return _bad("command_id")
        language = (self.b.settings.get("languages.data", ["en"]) or ["en"])[0]
        request_id = self.b.submit_text(command_id, (text or "").strip() or None, language)
        return ApiResponse(body={"request_id": request_id})

    # --- interface language and General page (LNG-10, INS-9) -----------------------------------------

    def locales(self, request: ApiRequest) -> ApiResponse:
        language = request.query.get("language") or self.language()
        if language not in UI_LANGUAGES:
            language = "en"
        return ApiResponse(body={"language": language, "strings": self.b.strings(language)})

    def general(self, _: ApiRequest) -> ApiResponse:
        names = {code: self.b.text(f"language.name.{code}", code) for code in UI_LANGUAGES}  # each in itself
        names = {code: name[:1].upper() + name[1:] for code, name in names.items()}
        return ApiResponse(body={"language": self.language(),
                                 "languages": [{"code": c, "name": names[c]} for c in UI_LANGUAGES]})  # fmt: skip

    def set_general(self, request: ApiRequest) -> ApiResponse:
        language = _field(request, "language", str)
        if language not in UI_LANGUAGES:
            return _bad("language")
        errors = self.b.update_settings({"ui.language": language})
        if errors:
            return ApiResponse(400, {"error": "invalid", "details": [str(e) for e in errors]})
        return ApiResponse(body={"language": language})

    def autostart(self, _: ApiRequest) -> ApiResponse:
        if self.b.autostart is None:
            return ApiResponse(body={"available": False})
        state = self.b.autostart.state()  # read from Windows each time (D25)
        return ApiResponse(body={"available": True, "enabled": state.enabled, "reason": state.reason})

    def set_autostart(self, request: ApiRequest) -> ApiResponse:
        enabled = _field(request, "enabled", bool)
        if enabled is None:
            return _bad("enabled")
        if self.b.autostart is None:
            return ApiResponse(409, {"error": "not_available"})
        self.b.autostart.set(enabled)
        return self.autostart(request)

    def open_startup_settings(self, _: ApiRequest) -> ApiResponse:
        self.b.open_uri(WINDOWS_STARTUP_SETTINGS)
        return ApiResponse(body={"ok": True})


def _field(request: ApiRequest, name: str, kind: type) -> Any:
    body = request.body if isinstance(request.body, dict) else {}
    value = body.get(name)
    if kind is bool:
        return value if isinstance(value, bool) else None
    return value if isinstance(value, kind) else None


def _int(value: str | None, default: int, low: int, high: int) -> int:
    try:
        number = int(value) if value is not None else default
    except ValueError:
        number = default
    return max(low, min(high, number))


def _bad(field_name: str) -> ApiResponse:
    return ApiResponse(400, {"error": "bad_field", "field": field_name})
