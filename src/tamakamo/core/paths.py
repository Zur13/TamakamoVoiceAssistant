# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Locations on disk (architecture 4.1, INS-4, INS-5)."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APP_FOLDER = "Tamakamo"
DEFAULT_MODELS_DIR = r"%LOCALAPPDATA%\Tamakamo\models"


def expand_path(value: str, env: Mapping[str, str] | None = None) -> Path:
    """Expand ``%VAR%`` and ``~`` in a settings path. Unknown variables stay as they are."""
    env = os.environ if env is None else env
    out, i = [], 0
    while i < len(value):
        if value[i] == "%":
            end = value.find("%", i + 1)
            if end > i + 1:
                name = value[i + 1 : end]
                match = next((v for k, v in env.items() if k.upper() == name.upper()), None)
                if match is not None:
                    out.append(match)
                    i = end + 1
                    continue
        out.append(value[i])
        i += 1
    return Path(os.path.expanduser("".join(out)))


def is_latin_path(path: Path | str) -> bool:
    """True if the path has only ASCII characters; native libraries fail on others (INS-5)."""
    return str(path).isascii()


def find_program_dir() -> Path:
    """The folder holding ``locales``, ``builtin``, ``responses``, ``catalog`` and ``sounds``.

    ``TAMAKAMO_PROGRAM_DIR`` wins; otherwise the nearest parent of this package that holds ``locales``
    (the repository root in development, the app folder after installation).
    """
    override = os.environ.get("TAMAKAMO_PROGRAM_DIR")
    if override:
        return Path(override)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "locales").is_dir():
            return parent
    raise FileNotFoundError("program folder with locales/ not found; set TAMAKAMO_PROGRAM_DIR")


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Every location the app reads or writes."""

    program_dir: Path
    settings_dir: Path
    local_dir: Path

    @classmethod
    def from_environment(cls, program_dir: Path | None = None, env: Mapping[str, str] | None = None) -> "AppPaths":
        env = os.environ if env is None else env
        appdata = env.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        localappdata = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return cls(
            program_dir=program_dir or find_program_dir(),
            settings_dir=Path(appdata) / APP_FOLDER,
            local_dir=Path(localappdata) / APP_FOLDER,
        )

    # --- shipped with the program -----------------------------------------------------------------
    @property
    def locales_dir(self) -> Path:
        return self.program_dir / "locales"

    @property
    def builtin_dir(self) -> Path:
        return self.program_dir / "builtin"

    @property
    def responses_dir(self) -> Path:
        return self.program_dir / "responses"

    @property
    def catalog_file(self) -> Path:
        return self.program_dir / "catalog" / "catalog.json"

    @property
    def sounds_dir(self) -> Path:
        return self.program_dir / "sounds"

    @property
    def speexdsp_dll(self) -> Path:
        """The project-built echo canceller library: in the installed app, else the development build."""
        installed = self.program_dir / "lib" / "libspeexdsp.dll"
        return installed if installed.is_file() else self.program_dir / "build" / "speexdsp" / "libspeexdsp.dll"

    # --- settings (%APPDATA%\Tamakamo) ------------------------------------------------------------
    @property
    def settings_file(self) -> Path:
        return self.settings_dir / "settings.yaml"

    @property
    def commands_file(self) -> Path:
        return self.settings_dir / "commands.yaml"

    @property
    def scripts_file(self) -> Path:
        return self.settings_dir / "scripts.yaml"

    @property
    def user_responses_file(self) -> Path:
        return self.settings_dir / "responses.yaml"

    @property
    def wizard_file(self) -> Path:
        return self.settings_dir / "wizard.json"

    @property
    def consents_file(self) -> Path:
        return self.settings_dir / "consents.json"

    @property
    def user_locales_dir(self) -> Path:
        return self.settings_dir / "locales"

    @property
    def user_sounds_dir(self) -> Path:
        return self.settings_dir / "sounds"

    @property
    def wake_samples_dir(self) -> Path:
        return self.settings_dir / "wake_samples"

    @property
    def history_file(self) -> Path:
        return self.settings_dir / "history" / "history.jsonl"

    # --- local data (%LOCALAPPDATA%\Tamakamo) -----------------------------------------------------
    @property
    def logs_dir(self) -> Path:
        return self.local_dir / "logs"

    @property
    def echo_file(self) -> Path:
        return self.local_dir / "echo.json"

    @property
    def ducking_file(self) -> Path:
        return self.local_dir / "ducking.json"
