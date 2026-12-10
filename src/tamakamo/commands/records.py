# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Command records and ``commands.yaml`` (architecture 4.4, D15, CMD-2, CMD-7, CMD-9, CMD-25, CMD-26).

Rules:

- An invalid file never applies: the last valid commands stay and the error is reported with its line.
- Unknown command fields are kept and ignored (LLM-13); unknown top-level keys are errors.
- Phrases are stored per command language (D15); ``data.language`` is ``@primary``, a language code or
  ``none``; the answer language defaults to the data language, or to the primary output language for a
  command without data.
"""

import copy
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tamakamo.core.files import FileError, YamlDocument, atomic_write_text, dump_yaml, load_yaml, load_yaml_file

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
PRIMARY = "@primary"
NO_LANGUAGE = "none"
DATA_MODES = ("none", "optional", "required")
RUN_MODES = ("foreground", "background")
IF_RUNNING = ("refuse", "restart")
_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_LANG = re.compile(r"^[a-z]{2,3}$")

BUILTIN_TYPES = {
    "echo": ("core.echo", "required"),
    "question": ("llm.answer", "required"),
    "repeat": ("core.repeat", "none"),
    "explain": ("llm.explain", "optional"),
    "stop": ("core.stop", "none"),
}
"""Built-in command ids, their fixed action types and default data modes (CMD-17)."""


@dataclass(frozen=True, slots=True)
class CommandRecord:
    id: str
    title: str
    action_type: str
    params: Mapping[str, Any] = field(default_factory=dict)
    phrases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    enabled: bool = True
    builtin: bool = False
    data_language: str = PRIMARY
    data_mode: str = "required"
    data_max_seconds: float | None = None
    output_language: str | None = None
    script_voices: Mapping[str, str] = field(default_factory=dict)
    speak: bool = True
    show: bool = True
    record_history: bool = True
    extra: Mapping[str, Any] = field(default_factory=dict)

    def resolved_data_language(self, primary_data: str) -> str | None:
        if self.data_mode == "none" or self.data_language == NO_LANGUAGE:
            return None
        return primary_data if self.data_language == PRIMARY else self.data_language

    def answer_language(self, primary_data: str, primary_output: str) -> str:
        """``output.language``, else the data language, else the primary output language."""
        if self.output_language:
            return self.output_language
        return self.resolved_data_language(primary_data) or primary_output

    def history_depth(self) -> int:
        default = 1 if self.action_type == "llm.explain" else 0
        value = self.params.get("history", default)
        return value if isinstance(value, int) else default


@dataclass(frozen=True, slots=True)
class CommandSet:
    version: int
    commands: tuple[CommandRecord, ...]

    def get(self, command_id: str) -> CommandRecord | None:
        return next((c for c in self.commands if c.id == command_id), None)


# --- parsing --------------------------------------------------------------------------------------


class _Reporter:
    """Collects errors with their YAML lines."""

    def __init__(self, doc: YamlDocument, path: Path | None) -> None:
        self.doc, self.path = doc, path
        self.errors: list[FileError] = []

    def __call__(self, key_path: str, message: str) -> None:
        text = f"{key_path}: {message}" if key_path else message
        self.errors.append(FileError(self.path, text, self.doc.line(key_path)))

    @property
    def count(self) -> int:
        return len(self.errors)


def parse_commands(doc: YamlDocument, path: Path | None = None) -> tuple[CommandSet | None, list[FileError]]:
    err = _Reporter(doc, path)
    errors = err.errors
    data = doc.data
    if not isinstance(data, Mapping):
        err("", "the file must hold a mapping")
        return None, errors
    if data.get("version") != FORMAT_VERSION:
        err("version", f"expected version: {FORMAT_VERSION}")
    for key in data:
        if key not in ("version", "commands"):
            err(str(key), "unknown key")
    raw = data.get("commands")
    if not isinstance(raw, list):
        err("commands", "expected a list of commands")
        return None, errors
    records: list[CommandRecord] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        record = _parse_command(item, f"commands[{index}]", err)
        if record is None:
            continue
        if record.id in seen:
            err(f"commands[{index}].id", "duplicate id")
        seen.add(record.id)
        records.append(record)
    if errors:
        return None, errors
    return CommandSet(FORMAT_VERSION, tuple(records)), []


_KNOWN = {"id", "title", "builtin", "enabled", "phrases", "data", "action", "output", "history"}


def _parse_command(item: Any, where: str, err: _Reporter) -> CommandRecord | None:
    before = err.count
    if not isinstance(item, Mapping):
        err(where, "expected a mapping")
        return None
    cid = item.get("id")
    if not isinstance(cid, str) or not _ID.match(cid):
        err(f"{where}.id", "expected an id of lowercase Latin letters, digits, '_', '.' or '-'")
        return None
    title = item.get("title", cid)
    if not isinstance(title, str):
        err(f"{where}.title", "expected text")
    builtin = bool(item.get("builtin", False))
    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        err(f"{where}.enabled", "expected true or false")
    phrases = _parse_phrases(item.get("phrases", {}), f"{where}.phrases", err)

    data = item.get("data", {}) or {}
    if not isinstance(data, Mapping):
        err(f"{where}.data", "expected a mapping")
        data = {}
    mode = data.get("mode", "required")
    language = data.get("language", PRIMARY)
    max_seconds = data.get("max_seconds")
    if mode not in DATA_MODES:
        err(f"{where}.data.mode", "expected none, optional or required")
    if not (language in (PRIMARY, NO_LANGUAGE) or (isinstance(language, str) and _LANG.match(language))):
        err(f"{where}.data.language", "expected @primary, none or a language code")
    if language == NO_LANGUAGE and mode != "none":
        err(f"{where}.data", "data.language none needs mode none")
    if max_seconds is not None and (isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or max_seconds <= 0):
        err(f"{where}.data.max_seconds", "expected a positive number of seconds")

    action = item.get("action")
    if not isinstance(action, Mapping) or not isinstance(action.get("type"), str):
        err(f"{where}.action", "expected {type, params}")
        return None
    action_type = action["type"]
    params = action.get("params", {}) or {}
    if not isinstance(params, Mapping):
        err(f"{where}.action.params", "expected a mapping")
        params = {}
    _check_params(action_type, params, f"{where}.action.params", err)
    if builtin and cid in BUILTIN_TYPES and BUILTIN_TYPES[cid][0] != action_type:
        err(f"{where}.action.type", f"the built-in command {cid} has the fixed type {BUILTIN_TYPES[cid][0]}")

    output = item.get("output", {}) or {}
    if not isinstance(output, Mapping):
        err(f"{where}.output", "expected a mapping")
        output = {}
    out_language = output.get("language")
    if out_language is not None and not (isinstance(out_language, str) and _LANG.match(out_language)):
        err(f"{where}.output.language", "expected a language code")
    script_voices = output.get("script_voices", {}) or {}
    if not isinstance(script_voices, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in script_voices.items()):
        err(f"{where}.output.script_voices", "expected a mapping of script to language")
        script_voices = {}
    speak, show = output.get("speak", True), output.get("show", True)
    if not isinstance(speak, bool) or not isinstance(show, bool):
        err(f"{where}.output", "speak and show must be true or false")

    history = item.get("history", {}) or {}
    record = history.get("record", True) if isinstance(history, Mapping) else True
    if not isinstance(record, bool):
        err(f"{where}.history.record", "expected true or false")

    if err.count != before:
        return None
    return CommandRecord(
        id=cid,
        title=title,
        action_type=action_type,
        params=dict(params),
        phrases=phrases,
        enabled=enabled,
        builtin=builtin,
        data_language=language,
        data_mode=mode,
        data_max_seconds=float(max_seconds) if max_seconds is not None else None,
        output_language=out_language,
        script_voices=dict(script_voices),
        speak=speak,
        show=show,
        record_history=record,
        extra={k: v for k, v in item.items() if k not in _KNOWN},
    )


def _parse_phrases(value: Any, where: str, err: _Reporter) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        err(where, "expected phrases per command language, e.g. {en: [...]}")
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for language, phrases in value.items():
        if not isinstance(language, str) or not _LANG.match(language):
            err(f"{where}.{language}", "expected a language code")
            continue
        if not isinstance(phrases, list) or not all(isinstance(p, str) and p.strip() for p in phrases):
            err(f"{where}.{language}", "expected a list of phrases")
            continue
        out[language] = tuple(" ".join(p.split()) for p in phrases)
    return out


def _check_params(action_type: str, params: Mapping[str, Any], where: str, err: _Reporter) -> None:
    if "history" in params:
        depth = params["history"]
        low = 1 if action_type == "llm.explain" else 0
        if isinstance(depth, bool) or not isinstance(depth, int) or not low <= depth <= 3:
            err(f"{where}.history", f"expected a whole number from {low} to 3")
    if action_type == "script.run":
        if not isinstance(params.get("script"), str):
            err(f"{where}.script", "a script command names a registered script")
        run = params.get("run", "foreground")
        if run not in RUN_MODES:
            err(f"{where}.run", "expected foreground or background")
        if params.get("if_running", "refuse") not in IF_RUNNING:
            err(f"{where}.if_running", "expected refuse or restart")
        if "timeout_s" in params:
            timeout = params["timeout_s"]
            if run != "background":
                err(f"{where}.timeout_s", "a command's own time limit needs run: background")
            elif isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                err(f"{where}.timeout_s", "expected a positive number of seconds")


# --- the file -------------------------------------------------------------------------------------


def builtin_commands(builtin_set: Mapping[str, Any], language: str, titles: Mapping[str, str]) -> list[dict[str, Any]]:
    """The five built-in command records with the shipped phrases of ``language`` (CMD-17)."""
    shipped = (builtin_set or {}).get("commands", {})
    out = []
    for cid, (action_type, mode) in BUILTIN_TYPES.items():
        phrases = list((shipped.get(cid) or {}).get("phrases", []))
        record: dict[str, Any] = {
            "id": cid,
            "builtin": True,
            "title": titles.get(cid, cid),
            "enabled": True,
            "phrases": {language: phrases} if phrases else {},
            "data": {"language": NO_LANGUAGE if mode == "none" else PRIMARY, "mode": mode},
            "action": {"type": action_type},
            "output": {"speak": True, "show": True},
        }
        if cid in ("repeat", "stop"):
            record["history"] = {"record": True}
        out.append(record)
    return out


class CommandsFile:
    """``commands.yaml`` with last-valid semantics (CMD-2).

    Every valid version applied is also kept in ``commands.last-valid.yaml``. An invalid file is reported
    (logged with its line) and left as the user wrote it; the version in use stays. At start that is the
    kept copy, or the built-ins when there is none, so a broken file never leaves the app without commands.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.backup_path = path.with_name(path.stem + ".last-valid.yaml")
        self.current: CommandSet = CommandSet(FORMAT_VERSION, ())
        self.errors: list[FileError] = []
        self.version = 0

    def load(self, default: Sequence[Mapping[str, Any]] | None = None) -> list[FileError]:
        """Apply the file if valid; a missing file is created from ``default`` (the built-ins)."""
        if not self.path.exists():
            text = dump_yaml({"version": FORMAT_VERSION, "commands": list(default or [])})
            parsed, errors = parse_commands(load_yaml(text), self.path)
            if parsed is not None:
                atomic_write_text(self.path, text)
                self._apply(parsed, text)
            self.errors = errors
            return errors
        try:
            doc = load_yaml_file(self.path)
        except FileError as exc:
            errors = [exc]
        else:
            parsed, errors = parse_commands(doc, self.path)
            if parsed is not None:
                self.errors = []
                self._apply(parsed, self.path.read_text(encoding="utf-8"))
                return []
        self.errors = errors
        for error in errors:
            log.warning("commands file invalid: %s", error)
        if self.version == 0:
            self._apply_fallback(default)
        return errors

    def save(self, records: Sequence[Mapping[str, Any]]) -> list[FileError]:
        """Validate and write raw command mappings (the Commands page, restore built-ins)."""
        text = dump_yaml({"version": FORMAT_VERSION, "commands": [copy.deepcopy(dict(r)) for r in records]})
        parsed, errors = parse_commands(load_yaml(text), self.path)
        if parsed is None:
            return errors
        atomic_write_text(self.path, text)
        self._apply(parsed, text)
        self.errors = []
        return []

    # --- edits by the Languages page (LNG-5, LNG-9) --------------------------------------------------

    def raw_records(self) -> list[dict[str, Any]]:
        """The commands as written in the file (the version in use), for an edit and ``save``."""
        try:
            data = load_yaml_file(self.path).data
        except (FileError, OSError):
            return []
        if not isinstance(data, Mapping) or not isinstance(data.get("commands"), list):
            return []
        return [copy.deepcopy(dict(r)) for r in data["commands"] if isinstance(r, Mapping)]

    def add_builtin_phrases(self, shipped: Sequence[Mapping[str, Any]], language: str) -> bool:
        """A new command language: built-in commands without phrases in it get the shipped ones at once
        (LNG-9, CMD-17). Other commands and other languages' phrases are left alone."""
        by_id = {r["id"]: r for r in shipped if isinstance(r.get("phrases"), Mapping) and r["phrases"].get(language)}
        records = self.raw_records()
        changed = False
        for record in records:
            if not record.get("builtin") or record.get("id") not in by_id:
                continue
            phrases = dict(record.get("phrases") or {})
            if phrases.get(language):
                continue
            phrases[language] = list(by_id[record["id"]]["phrases"][language])
            record["phrases"] = phrases
            changed = True
        return changed and not self.save(records)

    def using_language(self, language: str, kind: str | None = None) -> list[tuple[str, str]]:
        """Enabled commands (id, title) whose data language (``kind`` "data"), answer language
        ("output") or either (None) is ``language`` (LNG-5)."""
        fields = {"data": ("data_language",), "output": ("output_language",)}.get(kind or "", ("data_language", "output_language"))
        return [(c.id, c.title) for c in self.current.commands
                if c.enabled and any(getattr(c, f) == language for f in fields)]  # fmt: skip

    def set_enabled(self, command_ids: Sequence[str], enabled: bool) -> list[FileError]:
        wanted = set(command_ids)
        records = self.raw_records()
        for record in records:
            if record.get("id") in wanted:
                record["enabled"] = enabled
        return self.save(records)

    def _apply(self, parsed: CommandSet, text: str | None = None) -> None:
        self.current = parsed
        self.version += 1
        if text is not None:
            try:
                atomic_write_text(self.backup_path, text)
            except OSError as exc:
                log.warning("commands: cannot keep the last valid copy (%s)", exc.strerror)

    def _apply_fallback(self, default: Sequence[Mapping[str, Any]] | None) -> None:
        if self.backup_path.is_file():
            try:
                parsed, _ = parse_commands(load_yaml_file(self.backup_path), self.backup_path)
            except FileError:
                parsed = None
            if parsed is not None:
                log.warning("commands: using the last valid copy until the file is fixed")
                self._apply(parsed)
                return
        parsed, _ = parse_commands(load_yaml(dump_yaml({"version": FORMAT_VERSION, "commands": list(default or [])})))
        if parsed is not None:
            log.warning("commands: using the built-in commands until the file is fixed")
            self._apply(parsed)
