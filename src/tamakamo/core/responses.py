# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard responses (D24, RSP-1 ... RSP-7, architecture 4.6).

Shipped ``responses\\<lang>.yaml`` plus the user file ``responses.yaml``, which overrides field by field
and may add languages. ``text`` is a string or a list of variants, one chosen at random (RSP-7);
``mode`` overrides ``responses.mode`` for its code. Responses never fall back to another language.
An invalid user file does not apply; the shipped texts stay and the error is reported with its line.
"""

import logging
import random
import threading
import typing
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from tamakamo.contracts.common import ResponseCode
from tamakamo.contracts.core import ResponseEntry, ResponseMode
from tamakamo.core.files import FileError, YamlDocument, atomic_write_text, dump_yaml, load_yaml_file
from tamakamo.core.schema import LANGUAGE_RE

log = logging.getLogger(__name__)

RESPONSE_ORDER: tuple[str, ...] = typing.get_args(ResponseCode)
RESPONSE_CODES: frozenset[str] = frozenset(RESPONSE_ORDER)
MAX_TEXT = 500
MODES = ("words", "cue", "both")


class ResponseFiles:
    """Contracts ``ResponseCatalog`` and ``ResponseAdmin``."""

    def __init__(
        self,
        shipped_dir: Path,
        user_file: Path | None,
        default_mode: Callable[[], str] = lambda: "words",
        rng: random.Random | None = None,
    ) -> None:
        self._shipped_dir = shipped_dir
        self._user_file = user_file
        self._default_mode = default_mode
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
        self._shipped: dict[str, dict[str, dict[str, Any]]] = {}
        self._user: dict[str, dict[str, dict[str, Any]]] = {}
        self.errors: list[FileError] = []

    def load(self) -> list[FileError]:
        shipped: dict[str, dict[str, dict[str, Any]]] = {}
        errors: list[FileError] = []
        if self._shipped_dir.is_dir():
            for path in sorted(self._shipped_dir.glob("*.yaml")):
                try:
                    doc = load_yaml_file(path)
                    language, entries = _parse_shipped(path, doc)
                    shipped[language] = entries
                except FileError as exc:
                    errors.append(exc)
        with self._lock:
            user = self._user  # an invalid user file keeps the last valid one (architecture 10)
        if self._user_file is not None and self._user_file.exists():
            try:
                user = _parse_user(self._user_file, load_yaml_file(self._user_file))
            except FileError as exc:
                errors.append(exc)
        elif self._user_file is not None:
            user = {}
        with self._lock:
            self._shipped, self._user, self.errors = shipped, user, errors
        for error in errors:
            log.warning("responses file invalid: %s", error)
        return errors

    # --- contract ResponseCatalog -----------------------------------------------------------------

    def text(self, code: str, language: str) -> str | None:
        with self._lock:
            value = self._field(code, language, "text")
            if isinstance(value, list):
                value = self._rng.choice(value) if value else None
        return value or None

    def mode(self, code: str, language: str) -> ResponseMode:
        with self._lock:
            value = self._field(code, language, "mode")
        if value in MODES:
            return value  # type: ignore[return-value]
        default = self._default_mode()
        return default if default in MODES else "words"  # type: ignore[return-value]

    def languages(self) -> list[str]:
        with self._lock:
            return sorted(set(self._shipped) | set(self._user))

    def shipped_text(self, code: str, language: str) -> str | list[str] | None:
        """For "Restore default" on the Responses page."""
        with self._lock:
            return self._shipped.get(language, {}).get(code, {}).get("text")

    # --- contract ResponseAdmin (RSP-3) -------------------------------------------------------------

    def entries(self, language: str) -> list[ResponseEntry]:
        with self._lock:
            out = []
            for code in RESPONSE_ORDER:
                shipped = self._shipped.get(language, {}).get(code, {})
                user = self._user.get(language, {}).get(code, {})
                text = user.get("text", shipped.get("text"))
                out.append(ResponseEntry(
                    code, _frozen(text), _frozen(shipped.get("text")), user.get("mode", shipped.get("mode")),
                    shipped.get("mode"), bool(user),
                ))  # fmt: skip
            return out

    def set(self, language: str, code: str, text: str | list[str] | None, mode: str | None) -> list[str]:
        if not isinstance(language, str) or not LANGUAGE_RE.match(language):
            return ["language: invalid language code"]
        if code not in RESPONSE_CODES:
            return ["code: unknown response code"]
        if mode is not None and mode not in MODES:
            return ["mode: expected words, cue or both"]
        entry: dict[str, Any] = {}
        if text is not None:
            variants = [text] if isinstance(text, str) else list(text)
            variants = [" ".join(v.split()) for v in variants if isinstance(v, str) and v.strip()]
            if not variants or any(len(v) > MAX_TEXT for v in variants):
                return [f"text: expected 1 to {MAX_TEXT} characters per variant"]
            entry["text"] = variants[0] if len(variants) == 1 else variants
        if mode is not None:
            entry["mode"] = mode
        with self._lock:
            user = {lang: dict(entries) for lang, entries in self._user.items()}
            user.setdefault(language, {})
            if entry:
                user[language][code] = entry
            else:
                user[language].pop(code, None)
            self._write_locked(user)
        return []

    def restore(self, language: str, code: str) -> None:
        with self._lock:
            if code not in self._user.get(language, {}):
                return
            user = {lang: dict(entries) for lang, entries in self._user.items()}
            user[language].pop(code, None)
            self._write_locked(user)

    def _write_locked(self, user: dict[str, dict[str, dict[str, Any]]]) -> None:
        user = {lang: entries for lang, entries in user.items() if entries}
        if self._user_file is None:
            self._user = user
            return
        text = "# Your standard response texts (architecture 4.6); written by the Responses page.\n"
        text += dump_yaml({"version": 1, "responses": user})
        atomic_write_text(self._user_file, text)
        self._user = user
        log.info("responses file written")

    def _field(self, code: str, language: str, name: str) -> Any:
        user = self._user.get(language, {}).get(code, {})
        if name in user:
            return user[name]
        return self._shipped.get(language, {}).get(code, {}).get(name)


def _parse_entries(path: Path, doc: YamlDocument, data: Any, prefix: str) -> dict[str, dict[str, Any]]:
    if not isinstance(data, Mapping):
        raise FileError(path, f"{prefix}: expected a mapping of response codes", doc.line(prefix))
    out: dict[str, dict[str, Any]] = {}
    for code, entry in data.items():
        where = f"{prefix}.{code}"
        if code not in RESPONSE_CODES:
            raise FileError(path, f"{where}: unknown response code", doc.line(where))
        if not isinstance(entry, Mapping) or set(entry) - {"text", "mode"}:
            raise FileError(path, f"{where}: expected {{text, mode}}", doc.line(where))
        text = entry.get("text")
        if text is not None and not (
            isinstance(text, str) or (isinstance(text, list) and all(isinstance(t, str) and t for t in text))
        ):
            raise FileError(path, f"{where}.text: expected text or a list of texts", doc.line(f"{where}.text"))
        if "mode" in entry and entry["mode"] not in MODES:
            raise FileError(path, f"{where}.mode: expected words, cue or both", doc.line(f"{where}.mode"))
        out[str(code)] = dict(entry)
    return out


def _parse_shipped(path: Path, doc: YamlDocument) -> tuple[str, dict[str, dict[str, Any]]]:
    data = doc.data
    if not isinstance(data, Mapping) or data.get("version") != 1:
        raise FileError(path, "expected version: 1", doc.line("version"))
    language = data.get("language")
    if language != path.stem or not isinstance(language, str) or not LANGUAGE_RE.match(language):
        raise FileError(path, "language must match the file name", doc.line("language"))
    return language, _parse_entries(path, doc, data.get("responses"), "responses")


def _parse_user(path: Path, doc: YamlDocument) -> dict[str, dict[str, dict[str, Any]]]:
    data = doc.data
    if data is None:
        return {}
    if not isinstance(data, Mapping) or data.get("version") != 1:
        raise FileError(path, "expected version: 1", doc.line("version"))
    unknown = set(data) - {"version", "responses"}
    if unknown:
        key = sorted(unknown)[0]
        raise FileError(path, f"{key}: unknown key", doc.line(key))
    languages = data.get("responses") or {}
    if not isinstance(languages, Mapping):
        raise FileError(path, "responses: expected a mapping of languages", doc.line("responses"))
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for language, entries in languages.items():
        if not isinstance(language, str) or not LANGUAGE_RE.match(language):
            raise FileError(path, f"responses.{language}: invalid language code", doc.line(f"responses.{language}"))
        out[language] = _parse_entries(path, doc, entries, f"responses.{language}")
    return out


def _frozen(text: Any) -> str | tuple[str, ...] | None:
    if isinstance(text, list):
        return tuple(text)
    return text if isinstance(text, str) else None
