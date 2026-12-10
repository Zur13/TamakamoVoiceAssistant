# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The component catalog: schema, validation and queries (architecture 4.3, D8, DL-1, DL-12, LLM-9).

The catalog ships with the app as ``catalog\\catalog.json``; the release script (``tools/catalog``)
builds it and uses ``parse_catalog`` as its schema, so an entry without SHA-256 or licence class is
rejected both at build and at load.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CATALOG_VERSION = 1
COMPONENT_KINDS = ("vad", "wake_embedding", "wake_kws", "command_recognizer", "data_recognizer", "voice", "gpu_runtime")
LICENSE_CLASSES = ("open", "attribution", "share_alike", "non_commercial", "custom", "unknown")
OFFERED_CLASSES = frozenset({"open", "attribution", "share_alike"})
"""Licence classes offered by default (DL-12); the others are marked and need a separate confirmation."""
ARCHIVE_FORMATS = ("zip", "tar.bz2", "tar.gz", "tar.xz")
SINGLE_LANGUAGE_KINDS = frozenset({"command_recognizer", "voice"})

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LANG = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,200}$")


@dataclass(frozen=True, slots=True)
class CatalogFile:
    name: str
    url: str
    size: int
    sha256: str
    mirrors: tuple[str, ...] = ()

    @property
    def sources(self) -> tuple[str, ...]:
        """The URL, then the mirrors, in the order they are tried (DL-10)."""
        return (self.url, *self.mirrors)


@dataclass(frozen=True, slots=True)
class License:
    cls: str
    source: str
    spdx: str | None = None


@dataclass(frozen=True, slots=True)
class Component:
    id: str
    kind: str
    engine: str
    languages: tuple[str, ...]
    files: tuple[CatalogFile, ...]
    license: License
    revision: str | None = None
    archive: str | None = None
    extract: tuple[str, ...] = ()
    min_engine: str | None = None
    max_engine: str | None = None
    verified: bool = False
    recommended: bool = False
    obsolete: bool = False
    note: str = ""
    installed_size: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    """Kind-specific fields kept as data: ``grammar``, ``voice``, ``sample``, ``modes``, ``verified_on``."""

    @property
    def download_size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def needs_confirmation(self) -> bool:
        """A marked licence class, or GPU runtime (DL-12): never installed without a separate confirmation."""
        return self.license.cls not in OFFERED_CLASSES or self.kind == "gpu_runtime"

    @property
    def app_languages(self) -> tuple[str, ...]:
        """Primary subtags: the app's own language keys (``en-US`` serves ``en``)."""
        return tuple(dict.fromkeys(lang.split("-")[0].lower() for lang in self.languages))

    @property
    def grammar_supported(self) -> bool:
        grammar = self.extra.get("grammar")
        return bool(isinstance(grammar, Mapping) and grammar.get("supported"))


@dataclass(frozen=True, slots=True)
class LlmModelEntry:
    key: str
    quantization: str
    context_length: int
    vram_mib: int
    verified: bool = False


@dataclass(frozen=True, slots=True)
class Catalog:
    components: tuple[Component, ...]
    llm_models: tuple[LlmModelEntry, ...] = ()
    version: int = CATALOG_VERSION

    def get(self, component_id: str) -> Component | None:
        return next((c for c in self.components if c.id == component_id), None)

    def by_kind(self, kind: str) -> list[Component]:
        return [c for c in self.components if c.kind == kind]

    def for_language(self, kind: str, language: str) -> list[Component]:
        """Components of ``kind`` serving the app language key ``language``."""
        return [c for c in self.by_kind(kind) if language in c.app_languages]

    def command_languages(self) -> list[str]:
        """Languages offered for commands: a grammar-capable recogniser exists (LNG-2)."""
        return sorted({lang for c in self.by_kind("command_recognizer") if c.grammar_supported for lang in c.app_languages})


class CatalogError(ValueError):
    """The catalog is invalid; ``problems`` lists every problem found."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("invalid catalog: " + "; ".join(problems[:5]) + (" …" if len(problems) > 5 else ""))
        self.problems = list(problems)


def load_catalog(path: Path) -> Catalog:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogError([f"line {exc.lineno}: {exc.msg}"]) from None
    return parse_catalog(data)


_KNOWN_KEYS = {
    "id", "kind", "engine", "languages", "files", "license", "revision", "archive", "extract",
    "min_engine", "max_engine", "verified", "recommended", "obsolete", "note", "installed_size",
    "grammar", "voice", "sample", "modes", "verified_on",
}  # fmt: skip
_EXTRA_KEYS = ("grammar", "voice", "sample", "modes", "verified_on")


def parse_catalog(data: Any) -> Catalog:
    """Validate and build a catalog; collects every problem before raising ``CatalogError``."""
    problems: list[str] = []
    if not isinstance(data, Mapping):
        raise CatalogError(["the catalog must be a JSON object"])
    if data.get("catalog_version") != CATALOG_VERSION:
        problems.append(f"catalog_version must be {CATALOG_VERSION}")
    raw_components = data.get("components")
    if not isinstance(raw_components, list):
        raise CatalogError([*problems, "components must be a list"])
    components: list[Component] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_components):
        where = f"components[{index}]"
        if not isinstance(raw, Mapping):
            problems.append(f"{where}: must be an object")
            continue
        cid = raw.get("id")
        where = f"{where} ({cid})" if isinstance(cid, str) else where
        component = _parse_component(raw, where, problems)
        if component is None:
            continue
        if component.id in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(component.id)
        components.append(component)
    llm_models = _parse_llm_models(data.get("llm_models", []), problems)
    if problems:
        raise CatalogError(problems)
    return Catalog(tuple(components), tuple(llm_models))


def _parse_component(raw: Mapping[str, Any], where: str, problems: list[str]) -> Component | None:
    start = len(problems)
    unknown = set(raw) - _KNOWN_KEYS
    if unknown:
        problems.append(f"{where}: unknown fields {sorted(unknown)}")
    cid = raw.get("id")
    if not isinstance(cid, str) or not _ID.match(cid):
        problems.append(f"{where}: id must be lowercase Latin letters, digits, '.', '_' or '-'")
    kind = raw.get("kind")
    if kind not in COMPONENT_KINDS:
        problems.append(f"{where}: kind must be one of {', '.join(COMPONENT_KINDS)}")
    engine = raw.get("engine")
    if not isinstance(engine, str) or not engine:
        problems.append(f"{where}: engine is required")
    languages = raw.get("languages")
    if not isinstance(languages, list) or not all(isinstance(x, str) and _LANG.match(x) for x in languages):
        problems.append(f"{where}: languages must be a list of BCP 47 codes")
        languages = []
    elif kind in SINGLE_LANGUAGE_KINDS and len(languages) != 1:
        problems.append(f"{where}: a {kind} has exactly one language")
    files = _parse_files(raw.get("files"), where, problems)
    license_ = _parse_license(raw.get("license"), where, problems)
    archive = raw.get("archive")
    if archive is not None and archive not in ARCHIVE_FORMATS:
        problems.append(f"{where}: archive must be one of {', '.join(ARCHIVE_FORMATS)}")
    if archive is not None and len(files) != 1:
        problems.append(f"{where}: a component with an archive has exactly one file")
    extract = raw.get("extract", [])
    if not isinstance(extract, list) or not all(isinstance(x, str) and x for x in extract):
        problems.append(f"{where}: extract must be a list of member names")
        extract = []
    elif extract and archive is None:
        problems.append(f"{where}: extract needs an archive")
    if kind == "command_recognizer":
        grammar = raw.get("grammar")
        if not isinstance(grammar, Mapping) or not isinstance(grammar.get("supported"), bool):
            problems.append(f"{where}: a command_recognizer needs grammar.supported")
    for key in ("revision", "min_engine", "max_engine", "note"):
        if key in raw and raw[key] is not None and not isinstance(raw[key], str):
            problems.append(f"{where}: {key} must be text")
    for key in ("verified", "recommended", "obsolete"):
        if key in raw and not isinstance(raw[key], bool):
            problems.append(f"{where}: {key} must be true or false")
    installed_size = raw.get("installed_size")
    if installed_size is not None and (not isinstance(installed_size, int) or installed_size <= 0):
        problems.append(f"{where}: installed_size must be a positive whole number")
    if len(problems) > start or license_ is None:
        return None
    return Component(
        id=cid,  # type: ignore[arg-type]
        kind=kind,  # type: ignore[arg-type]
        engine=engine,  # type: ignore[arg-type]
        languages=tuple(languages),
        files=tuple(files),
        license=license_,
        revision=raw.get("revision"),
        archive=archive,
        extract=tuple(extract),
        min_engine=raw.get("min_engine"),
        max_engine=raw.get("max_engine"),
        verified=raw.get("verified", False),
        recommended=raw.get("recommended", False),
        obsolete=raw.get("obsolete", False),
        note=raw.get("note") or "",
        installed_size=installed_size,
        extra={k: raw[k] for k in _EXTRA_KEYS if k in raw},
    )


def _parse_files(raw: Any, where: str, problems: list[str]) -> list[CatalogFile]:
    if not isinstance(raw, list) or not raw:
        problems.append(f"{where}: files must be a non-empty list")
        return []
    out: list[CatalogFile] = []
    names: set[str] = set()
    for i, f in enumerate(raw):
        fw = f"{where}.files[{i}]"
        if not isinstance(f, Mapping):
            problems.append(f"{fw}: must be an object")
            continue
        name, url, size, sha = f.get("name"), f.get("url"), f.get("size"), f.get("sha256")
        mirrors = f.get("mirrors", [])
        ok = True
        if not isinstance(name, str) or not _FILE_NAME.match(name) or ".." in name:
            problems.append(f"{fw}: name must be a plain file name")
            ok = False
        elif name in names:
            problems.append(f"{fw}: duplicate file name")
            ok = False
        if not isinstance(url, str) or not url.startswith("https://"):
            problems.append(f"{fw}: url must be https")
            ok = False
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            problems.append(f"{fw}: size must be a positive whole number")
            ok = False
        if not isinstance(sha, str) or not _SHA256.match(sha):
            problems.append(f"{fw}: sha256 must be 64 lowercase hex digits")
            ok = False
        if not isinstance(mirrors, list) or not all(isinstance(m, str) and m.startswith("https://") for m in mirrors):
            problems.append(f"{fw}: mirrors must be https URLs")
            ok = False
        if ok:
            names.add(name)
            out.append(CatalogFile(name, url, size, sha, tuple(mirrors)))
    return out


def _parse_license(raw: Any, where: str, problems: list[str]) -> License | None:
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: license is required")
        return None
    cls, source, spdx = raw.get("class"), raw.get("source"), raw.get("spdx")
    if cls not in LICENSE_CLASSES:
        problems.append(f"{where}: license.class must be one of {', '.join(LICENSE_CLASSES)}")
        return None
    if not isinstance(source, str) or not source:
        problems.append(f"{where}: license.source is required")
        return None
    if spdx is not None and not isinstance(spdx, str):
        problems.append(f"{where}: license.spdx must be text")
        return None
    return License(cls, source, spdx)


def _parse_llm_models(raw: Any, problems: list[str]) -> list[LlmModelEntry]:
    if not isinstance(raw, list):
        problems.append("llm_models must be a list")
        return []
    out = []
    for i, m in enumerate(raw):
        where = f"llm_models[{i}]"
        if not isinstance(m, Mapping):
            problems.append(f"{where}: must be an object")
            continue
        key, quant, ctx, vram = m.get("key"), m.get("quantization"), m.get("context_length"), m.get("vram_mib")
        if not (isinstance(key, str) and key and isinstance(quant, str) and isinstance(ctx, int) and isinstance(vram, int)):
            problems.append(f"{where}: needs key, quantization, context_length and vram_mib")
            continue
        out.append(LlmModelEntry(key, quant, ctx, vram, bool(m.get("verified", False))))
    return out
