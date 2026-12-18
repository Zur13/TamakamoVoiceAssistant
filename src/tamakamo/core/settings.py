# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``settings.yaml``: schema, validation, migration, atomic write and change events (D6, INS-7, 4.2).

Rules:

- Unknown keys are errors; missing keys get their defaults.
- An invalid file never applies: the last valid settings stay (in memory, else the copy
  ``settings.last-valid.yaml`` written after each valid apply, else the defaults) and the error is
  reported with its line.
- After a valid file is applied, ``settings.changed`` carries the changed dotted paths and the version
  counter, which grows by one per apply.
- A file from a newer format version is refused; an older one is migrated and written back.
"""

import copy
import logging
import re
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import SettingsChanged
from tamakamo.core.files import FileError, YamlDocument, atomic_write_text, dump_yaml, load_yaml_file
from tamakamo.core.paths import DEFAULT_MODELS_DIR, expand_path, is_latin_path
from tamakamo.core.schema import (
    AnyOf,
    Bool,
    Errors,
    Lang,
    ListOf,
    MapOf,
    Num,
    Obj,
    Opaque,
    Str,
)

log = logging.getLogger(__name__)

FORMAT_VERSION = 1

Migration = Callable[[dict[str, Any]], dict[str, Any]]
MIGRATIONS: dict[int, Migration] = {}
"""``MIGRATIONS[n]`` turns a version-``n`` tree into a version ``n + 1`` tree."""


def _latin_models_dir(value: str) -> str | None:
    if not is_latin_path(expand_path(value)):
        return "the models folder path must use only Latin letters (INS-5)"
    return None


_DEVICE = AnyOf(
    options=(
        Str(choices=("auto",)),
        Obj({"name": Str(), "hostapi": Str(default="Windows WASAPI")}),
    ),
    default="auto",
)
_VOICE = AnyOf(options=(Str(), Obj({"id": Str(), "speaker": Num(default=0, minimum=0, integer=True)})))
_SCRIPT = Str(pattern=re.compile(r"^[a-z]+$"))


def _cue(sound: str) -> Obj:
    return Obj({"enabled": Bool(default=True), "sound": Str(default=sound)})


SETTINGS_SCHEMA = Obj(
    {
        "version": Num(default=FORMAT_VERSION, integer=True, minimum=1),
        "ui": Obj({"language": Lang("en")}),
        "languages": Obj(
            {
                "command": Lang("en"),
                "data": ListOf(item=Lang(), default=lambda: ["en"], min_items=1, unique=True),
                "output": ListOf(item=Lang(), default=lambda: ["en"], min_items=1, unique=True),
                "script_voices": MapOf(value=Lang(), key=_SCRIPT),
            }
        ),
        "audio": Obj(
            {
                "input_device": _DEVICE,
                "output_device": _DEVICE,
                "echo_canceller": Str(default="speex"),
                "echo_devices": MapOf(value=Str(choices=("on", "off"))),  # by output device; absent: by its type
                "other_apps": Obj(
                    {
                        "mode": Str(default="duck", choices=("none", "duck", "pause")),
                        "duck_level": Num(default=0.2, minimum=0, maximum=1),
                    }
                ),
            }
        ),
        "cues": Obj(
            {
                "volume": Num(default=0.5, minimum=0, maximum=1),
                "listening": _cue("tick"),
                "intake_closed": _cue("click"),
                "not_recognized": _cue("low"),
                "stopped": _cue("drop"),
                "response": Obj({"sound": Str(default="chime")}),
            }
        ),
        "hotkeys": Obj({"stop": Str(default="Ctrl+Alt+S"), "pause_listening": Str(default="Ctrl+Alt+M")}),
        "wake": Obj({"phrase": Str(default="Hey Tamakamo")}),
        "input": Obj(
            {
                "pipeline": Str(default="phrase_command_data"),
                "pipeline_settings": Opaque(default=lambda: {"data_max_seconds": 30}),
                "engines": Obj(
                    {
                        "vad": Str(default="silero"),
                        "wake_detector": ListOf(item=Str(), default=lambda: ["dtw", "sherpa_kws"], min_items=1),
                        "command_recognizer": Str(default="vosk"),
                        "data_recognizer": Str(default="faster_whisper"),
                    }
                ),
                "engine_settings": MapOf(value=Opaque()),
            }
        ),
        "output": Obj({"voices": MapOf(value=_VOICE, key=Lang())}),
        "components": Obj({"models_dir": Str(default=DEFAULT_MODELS_DIR, check_fn=_latin_models_dir)}),
        "llm": Obj(
            {
                "provider": Str(default="lmstudio"),
                "model": Str(default=""),
                "settings": Opaque(),
                "prompt": Obj({"recognition_hint": Bool(default=True)}),
            }
        ),
        "history": Obj(
            {
                "enabled": Bool(default=True),
                "save_to_disk": Bool(default=True),
                "max_entries": Num(default=1000, minimum=1, maximum=100000, integer=True),
            }
        ),
        "responses": Obj(
            {"mode": Str(default="words", choices=("words", "cue", "both")), "speak_reason": Bool(default=False)}
        ),
        "privacy": Obj(
            {"offline_only": Bool(default=True), "log_text": Bool(default=False), "save_audio": Bool(default=False)}
        ),
    }
)

SubtreeValidator = Callable[[Any, str], Errors]
"""Checks a provider subtree (``input.pipeline_settings``, ``llm.settings`` …) against a descriptor."""


def default_settings() -> dict[str, Any]:
    return SETTINGS_SCHEMA.default_value()


def validate(data: Any, validators: Mapping[str, SubtreeValidator] | None = None) -> tuple[dict[str, Any], Errors]:
    """Normalise and check a settings tree. Returns ``(settings, errors)``."""
    errors: Errors = []
    out = SETTINGS_SCHEMA.check(data, "", errors)
    for path, validator in (validators or {}).items():
        errors.extend(validator(_get(out, path), path))
    return out, errors


def migrate(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Bring a tree to ``FORMAT_VERSION``. Returns ``(tree, migrated)``; refuses newer versions."""
    version = data.get("version", FORMAT_VERSION)
    if not isinstance(version, int) or version < 1:
        raise ValueError("version must be a whole number from 1")
    if version > FORMAT_VERSION:
        raise ValueError(f"written by a newer version of the app (format {version}, supported {FORMAT_VERSION})")
    migrated = False
    while version < FORMAT_VERSION:
        data = MIGRATIONS[version](copy.deepcopy(data))
        version += 1
        data["version"] = version
        migrated = True
    return data, migrated


def changed_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Dotted paths whose values differ; lists and scalars compare whole."""
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        out: list[str] = []
        for key in sorted(set(old) | set(new), key=str):
            sub = f"{prefix}.{key}" if prefix else str(key)
            if key not in old or key not in new:
                out.append(sub)
            else:
                out.extend(changed_paths(old[key], new[key], sub))
        return out
    return [] if old == new else [prefix]


def _get(tree: Any, path: str, default: Any = None) -> Any:
    node = tree
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def _set(tree: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = tree
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


class SettingsStore:
    """The applied settings (contract ``Settings``) and their file."""

    def __init__(
        self,
        path: Path,
        bus: EventBus | None = None,
        validators: Mapping[str, SubtreeValidator] | None = None,
    ) -> None:
        self.path = path
        self.backup_path = path.with_name(path.stem + ".last-valid.yaml")
        self._bus = bus
        self._validators = dict(validators or {})
        self._lock = threading.RLock()
        self._data: dict[str, Any] = default_settings()
        self._version = 0
        self.errors: list[FileError] = []

    # --- contract Settings ------------------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    def get(self, path: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(_get(self._data, path, default))

    def snapshot(self) -> Mapping[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    # --- loading ----------------------------------------------------------------------------------

    def set_validator(self, path: str, validator: SubtreeValidator) -> None:
        """Register a provider-subtree check; applies from the next load or update."""
        with self._lock:
            self._validators[path] = validator

    def load(self) -> list[FileError]:
        """Read the file and apply it if valid. A missing file is created with the defaults."""
        with self._lock:
            if not self.path.exists():
                self._apply(default_settings(), write=True)
                self.errors = []
                return []
            data, errors = self._read(self.path)
            if errors:
                self.errors = errors
                for error in errors:
                    log.warning("settings file invalid: %s", error)
                if self._version == 0:
                    self._apply_fallback()
                return errors
            self.errors = []
            self._apply(data, write=False)
            return []

    def reload(self) -> list[FileError]:
        """Re-read the file after an outside edit; same rules as ``load``."""
        return self.load()

    def update(self, changes: Mapping[str, Any]) -> list[FileError]:
        """Set dotted paths, validate, write atomically and apply. Nothing changes on errors."""
        with self._lock:
            tree = copy.deepcopy(self._data)
            for path, value in changes.items():
                _set(tree, path, copy.deepcopy(value))
            normalised, errors = validate(tree, self._validators)
            if errors:
                return [FileError(self.path, f"{path}: {message}") for path, message in errors]
            self._apply(normalised, write=True)
            return []

    # --- internals --------------------------------------------------------------------------------

    def _read(self, path: Path) -> tuple[dict[str, Any], list[FileError]]:
        try:
            doc = load_yaml_file(path)
        except FileError as exc:
            return {}, [exc]
        except OSError as exc:
            return {}, [FileError(path, f"cannot read: {exc.strerror}")]
        raw = doc.data if doc.data is not None else {}
        if not isinstance(raw, dict):
            return {}, [FileError(path, "the file must hold a mapping", doc.line(""))]
        try:
            raw, migrated = migrate(raw)
        except ValueError as exc:
            return {}, [FileError(path, str(exc), doc.line("version"))]
        normalised, errors = validate(raw, self._validators)
        if errors:
            return {}, [_located(path, doc, p, m) for p, m in errors]
        if migrated:
            self._write(normalised)
        return normalised, []

    def _apply_fallback(self) -> None:
        if self.backup_path.exists():
            data, errors = self._read(self.backup_path)
            if not errors:
                self._apply(data, write=False, backup=False)
                return
        self._apply(default_settings(), write=False, backup=False)

    def _apply(self, data: dict[str, Any], *, write: bool, backup: bool = True) -> None:
        old = self._data
        self._data = data
        self._version += 1
        if write:
            self._write(data)
        if backup:
            atomic_write_text(self.backup_path, dump_yaml(data))
        keys = tuple(changed_paths(old, data)) if self._version > 1 else ()
        if self._bus is not None and (keys or self._version == 1):
            self._bus.publish(SettingsChanged(keys=keys, version=self._version))

    def _write(self, data: dict[str, Any]) -> None:
        header = "# Tamakamo settings (architecture 4.2). Unknown keys are errors.\n"
        atomic_write_text(self.path, header + dump_yaml(data))


def _located(path: Path, doc: YamlDocument, key_path: str, message: str) -> FileError:
    return FileError(path, f"{key_path}: {message}" if key_path else message, doc.line(key_path))
