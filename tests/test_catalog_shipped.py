# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The shipped model catalog (DL-13): it matches its source list, and offers everything a profile of any
of the six command languages needs. Network-free; ``tools/build_catalog.py --check`` re-hashes the files."""

import json
import sys
from pathlib import Path

import pytest

from tamakamo.components.admin import ComponentsAdminService
from tamakamo.components.catalog import load_catalog
from tamakamo.components.manager import ComponentManager
from tamakamo.ui.catalog_api import needed_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_catalog  # noqa: E402

LANGUAGES = ("en", "ru", "de", "it", "es", "fr")


def test_the_catalog_is_built_from_the_current_sources(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def no_network(url: str) -> None:
        raise AssertionError(f"catalog.json is out of date ({url}): run tools/build_catalog.py")

    monkeypatch.setattr(build_catalog, "_open", no_network)
    built = build_catalog.build(build_catalog.load_sources(), build_catalog.known_files(build_catalog.CATALOG), report=False)
    assert built == json.loads(build_catalog.CATALOG.read_text(encoding="utf-8"))


def test_every_file_is_pinned_and_free_to_download() -> None:
    catalog = load_catalog(build_catalog.CATALOG)
    for component in catalog.components:
        assert component.license.cls in ("open", "attribution"), component.id  # no extra confirmation (DL-12)
        for f in component.files:
            assert f.url.startswith("https://") and len(f.sha256) == 64 and f.size > 0, f.url
            if "huggingface.co" in f.url or "githubusercontent.com" in f.url:
                assert "/main/" not in f.url and "/resolve/main/" not in f.url, f.url  # a fixed commit


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_new_profile_gets_everything_it_needs(tmp_path: Path, language: str) -> None:
    manager = ComponentManager(load_catalog(build_catalog.CATALOG), tmp_path / "models")
    try:
        infos = ComponentsAdminService(manager).components()
    finally:
        manager.close()
    wanted = needed_components(infos, language, [language], [language], {})
    kinds = sorted({next(i.kind for i in infos if i.id == cid) for cid in wanted})
    assert kinds == ["command_recognizer", "data_recognizer", "vad", "voice", "wake_embedding", "wake_kws"], wanted
