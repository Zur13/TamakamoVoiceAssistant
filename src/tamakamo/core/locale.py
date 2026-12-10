# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Interface strings: ``locales\\<lang>.json`` with English fallback (D7, LNG-10, LNG-12, NFR-8).

A file holds ``{"meta": {"language", "name", "version"}, "strings": {dotted key: text}}``. A user file
in ``%APPDATA%\\Tamakamo\\locales\\`` overrides strings of a shipped language or adds a language; it
appears in the list without code changes. A string missing in a language comes from ``en.json``,
whose completeness is a build condition; a key missing even there shows as the key itself.
"""

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from tamakamo.core.files import FileError
from tamakamo.core.template import Template, TemplateError

log = logging.getLogger(__name__)

FALLBACK = "en"


@dataclass(frozen=True, slots=True)
class LocaleInfo:
    language: str
    name: str
    user: bool


class Locales:
    """All interface languages; thread-safe after ``load``."""

    def __init__(self, shipped_dir: Path, user_dir: Path | None = None) -> None:
        self._shipped_dir = shipped_dir
        self._user_dir = user_dir
        self._lock = threading.Lock()
        self._strings: dict[str, dict[str, Template]] = {}
        self._info: dict[str, LocaleInfo] = {}
        self._reported: set[tuple[str, str]] = set()
        self.errors: list[FileError] = []

    def load(self) -> list[FileError]:
        strings: dict[str, dict[str, Template]] = {}
        info: dict[str, LocaleInfo] = {}
        errors: list[FileError] = []
        for folder, user in ((self._shipped_dir, False), (self._user_dir, True)):
            if folder is None or not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.json")):
                try:
                    language, name, parsed = _read_locale(path)
                except FileError as exc:
                    errors.append(exc)
                    continue
                strings.setdefault(language, {}).update(parsed)
                if language not in info or user:
                    info[language] = LocaleInfo(language, name, user and language not in info)
        if FALLBACK not in strings:
            errors.append(FileError(self._shipped_dir / f"{FALLBACK}.json", "the English interface file is missing"))
        with self._lock:
            self._strings, self._info, self.errors = strings, info, errors
            self._reported.clear()
        for error in errors:
            log.warning("locale file invalid: %s", error)
        return errors

    def languages(self) -> list[LocaleInfo]:
        with self._lock:
            return sorted(self._info.values(), key=lambda i: i.language)

    def text(self, key: str, language: str, **values: object) -> str:
        """The string in ``language``, else English, else the key. Missing values stay as ``{name}``."""
        with self._lock:
            template = self._strings.get(language, {}).get(key)
            if template is None:
                template = self._strings.get(FALLBACK, {}).get(key)
                report = (language, key) not in self._reported
                self._reported.add((language, key))
            else:
                report = False
        if report:
            log.info("interface string %s missing in %s; English used", key, language)
        if template is None:
            return key
        return template.render(values, keep_missing=True)

    def table(self, language: str) -> dict[str, str]:
        """Every interface string for the pages: ``language`` over English, as template text (the page
        fills ``{name}`` placeholders itself)."""
        with self._lock:
            merged = {**self._strings.get(FALLBACK, {}), **self._strings.get(language, {})}
        return {key: template.text for key, template in merged.items()}

    def missing(self, language: str) -> list[str]:
        """Keys of the English file that ``language`` lacks (shown on the Languages page)."""
        with self._lock:
            return sorted(set(self._strings.get(FALLBACK, {})) - set(self._strings.get(language, {})))


def _read_locale(path: Path) -> tuple[str, str, dict[str, Template]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as exc:
        raise FileError(path, f"cannot read: {exc}") from None
    except json.JSONDecodeError as exc:
        raise FileError(path, exc.msg, exc.lineno) from None
    meta = data.get("meta") if isinstance(data, dict) else None
    strings = data.get("strings") if isinstance(data, dict) else None
    if not isinstance(meta, dict) or not isinstance(strings, dict):
        raise FileError(path, 'expected {"meta": {...}, "strings": {...}}')
    language, name = meta.get("language"), meta.get("name")
    if not isinstance(language, str) or not isinstance(name, str):
        raise FileError(path, "meta needs language and name")
    if language != path.stem:
        raise FileError(path, f"meta.language {language!r} differs from the file name")
    parsed: dict[str, Template] = {}
    for key, text in strings.items():
        if not isinstance(text, str):
            raise FileError(path, f"{key}: expected text")
        try:
            parsed[key] = Template(text)
        except TemplateError as exc:
            raise FileError(path, f"{key}: {exc}") from None
    return language, name, parsed
