# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the uninstaller removes from the user's profile, chosen by its three checkboxes (INS-6).

    pythonw -m tamakamo.app.uninstall [--models] [--settings] [--data]

The autostart entry is always removed. ``--models``: the components the app installed in the models
folder (its ``installed.json``), its downloads and that file; never the folder's other content, as the
user may have chosen an existing folder. ``--settings``: settings, commands, scripts and responses.
``--data``: wake phrase samples, history, logs and the run state. Folders the app made are removed once
empty. Only names the app writes are touched.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from tamakamo.core.files import load_yaml_file
from tamakamo.core.paths import AppPaths, expand_path

SETTINGS_NAMES = ("settings.yaml", "commands.yaml", "scripts.yaml", "responses.yaml", "consents.json",
                  "wizard.json", "sounds", "locales")  # fmt: skip
DATA_SETTINGS_NAMES = ("wake_samples", "history")
DATA_LOCAL_NAMES = ("logs", "echo.json", "ducking.json")
_COMPONENT_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")


def models_dir(paths: AppPaths) -> Path:
    """The configured models folder (settings ``components.models_dir``), else the default."""
    configured = None
    try:
        data = load_yaml_file(paths.settings_file).data
        configured = (data.get("components") or {}).get("models_dir") if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 - no or broken settings: the default folder
        pass
    return expand_path(str(configured)) if configured else paths.local_dir / "models"


def _delete(path: Path, removed: list[str]) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink(missing_ok=True)
    else:
        return
    removed.append(str(path))


def _remove_if_empty(folder: Path, removed: list[str]) -> None:
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
        removed.append(str(folder))


def remove_models(folder: Path, removed: list[str]) -> None:
    record = folder / "installed.json"
    try:
        components = json.loads(record.read_text(encoding="utf-8")).get("components", {})
    except (OSError, ValueError, AttributeError):
        components = {}
    for component_id in components:
        if _COMPONENT_ID.match(component_id) and component_id not in (".", ".."):
            _delete(folder / component_id, removed)
    _delete(folder / ".downloads", removed)
    _delete(record, removed)
    _remove_if_empty(folder, removed)


def remove(paths: AppPaths, *, models: bool = False, settings: bool = False, data: bool = False) -> list[str]:
    """Delete what the checked boxes cover; returns the removed paths."""
    removed: list[str] = []
    folder = models_dir(paths)  # read before the settings may go
    if models:
        remove_models(folder, removed)
    if settings:
        for name in SETTINGS_NAMES:
            _delete(paths.settings_dir / name, removed)
        for backup in paths.settings_dir.glob("*.last-valid.yaml"):
            _delete(backup, removed)
    if data:
        for name in DATA_SETTINGS_NAMES:
            _delete(paths.settings_dir / name, removed)
        for name in DATA_LOCAL_NAMES:
            _delete(paths.local_dir / name, removed)
    _remove_if_empty(paths.settings_dir, removed)
    _remove_if_empty(paths.local_dir, removed)
    return removed


def remove_autostart() -> None:
    from tamakamo.platform.autostart import WindowsAutostart

    WindowsAutostart(lambda: "").remove()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tamakamo.app.uninstall", description=__doc__.splitlines()[0])
    for name in ("models", "settings", "data"):
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args(argv)
    remove_autostart()
    removed = remove(AppPaths.from_environment(), models=args.models, settings=args.settings, data=args.data)
    if sys.stdout is not None:
        print(f"removed {len(removed)} items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
