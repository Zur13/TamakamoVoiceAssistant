# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the uninstaller removes (INS-6): each checkbox its own part, the models folder only by the app's
own record, and nothing else. Autostart removal runs on a scratch registry key."""

import json
import uuid
import winreg
from pathlib import Path

import pytest

from tamakamo.app.uninstall import models_dir, remove
from tamakamo.core.paths import AppPaths
from tamakamo.platform.autostart import WindowsAutostart


@pytest.fixture
def profile(tmp_path: Path) -> AppPaths:
    paths = AppPaths(tmp_path / "program", tmp_path / "Roaming" / "Tamakamo", tmp_path / "Local" / "Tamakamo")
    for folder in (paths.settings_dir, paths.local_dir):
        folder.mkdir(parents=True)
    for name in ("settings.yaml", "commands.yaml", "commands.last-valid.yaml", "scripts.yaml", "wizard.json"):
        (paths.settings_dir / name).write_text("version: 1\n", encoding="utf-8")
    for name in ("wake_samples/s1.wav", "history/history.jsonl", "sounds/bell.wav"):
        (paths.settings_dir / name).parent.mkdir(exist_ok=True)
        (paths.settings_dir / name).write_text("x", encoding="utf-8")
    (paths.local_dir / "logs").mkdir()
    (paths.local_dir / "logs" / "tamakamo.jsonl").write_text("{}", encoding="utf-8")
    (paths.local_dir / "echo.json").write_text("{}", encoding="utf-8")
    return paths


def install_models(folder: Path) -> None:
    for name in ("vosk-en", "piper-en", ".downloads/x"):
        (folder / name).mkdir(parents=True)
        (folder / name / "file").write_text("x", encoding="utf-8")
    (folder / "installed.json").write_text(json.dumps({"version": 1, "components": {"vosk-en": {}, "piper-en": {}, "..": {}}}),
                                           encoding="utf-8")  # fmt: skip


def test_each_box_removes_its_own_part(profile: AppPaths) -> None:
    remove(profile, data=True)
    assert not (profile.settings_dir / "wake_samples").exists() and not (profile.settings_dir / "history").exists()
    assert not profile.local_dir.exists()  # logs and run state were all it held
    assert (profile.settings_dir / "settings.yaml").is_file() and (profile.settings_dir / "sounds").is_dir()
    remove(profile, settings=True)
    assert not profile.settings_dir.exists()


def test_the_models_box_removes_only_what_the_app_installed(profile: AppPaths, tmp_path: Path) -> None:
    chosen = tmp_path / "My models"  # a folder the user already had
    install_models(chosen)
    (chosen / "keep.txt").write_text("mine", encoding="utf-8")
    (profile.settings_dir / "settings.yaml").write_text(f"version: 1\ncomponents:\n  models_dir: '{chosen}'\n", encoding="utf-8")
    assert models_dir(profile) == chosen
    remove(profile, models=True, settings=True)
    assert sorted(p.name for p in chosen.iterdir()) == ["keep.txt"]  # ".." in the record is never followed
    assert chosen.parent.is_dir()


def test_the_default_models_folder_goes_when_empty(profile: AppPaths) -> None:
    default = profile.local_dir / "models"
    install_models(default)
    remove(profile, models=True)
    assert not default.exists() and (profile.local_dir / "logs").is_dir()


def test_autostart_is_removed_with_windows_record_of_it() -> None:
    base = rf"Software\TamakamoTest\{uuid.uuid4().hex}"
    try:
        autostart = WindowsAutostart(lambda: "x", run_key=base + r"\Run", approved_key=base + r"\Approved")
        autostart.set(True)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base + r"\Approved") as key:
            winreg.SetValueEx(key, "Tamakamo", 0, winreg.REG_BINARY, bytes([3]) + bytes(11))
        autostart.remove()
        assert autostart.state().reason == "no_entry"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base + r"\Approved") as key, pytest.raises(FileNotFoundError):
            winreg.QueryValueEx(key, "Tamakamo")
        autostart.remove()  # already gone: no error
    finally:
        for sub in (r"\Run", r"\Approved", ""):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, base + sub)
            except OSError:
                pass
