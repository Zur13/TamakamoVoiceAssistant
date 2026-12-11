# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Setup wizard progress, ``wizard.json`` in the settings folder (FRS-1, architecture 6.1).

The app opens the wizard on a start without a finished ``wizard.json``. Completed steps are kept, so a
reopened wizard continues where it stopped; every step stays available later in settings (FRS-11).
A damaged file counts as a fresh start of the wizard, never as an error that stops the app.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any

from tamakamo.core.files import atomic_write_text

log = logging.getLogger(__name__)

STEPS = ("interface", "system", "audio", "languages", "components", "llm", "wake", "commands", "check", "finish")
STEP_NEEDS = {"wake": "wake_samples", "commands": "closed_command_list"}
"""Steps shown only when the audio pipeline declares the capability (D12)."""


def steps_for(capabilities: tuple[str, ...]) -> list[str]:
    return [s for s in STEPS if s not in STEP_NEEDS or STEP_NEEDS[s] in capabilities]


class WizardProgress:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": 1, "completed": [], "done": False}
        except (OSError, ValueError):
            log.warning("wizard progress unreadable; the wizard starts again")
            return {"version": 1, "completed": [], "done": False}
        completed = [s for s in data.get("completed", []) if s in STEPS] if isinstance(data, dict) else []
        return {"version": 1, "completed": completed, "done": bool(isinstance(data, dict) and data.get("done"))}

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._read()

    @property
    def done(self) -> bool:
        return bool(self.state()["done"])

    def mark(self, step: str, completed: bool = True) -> dict[str, Any]:
        if step not in STEPS:
            raise ValueError(step)
        with self._lock:
            data = self._read()
            steps = [s for s in data["completed"] if s != step] + ([step] if completed else [])
            data["completed"] = [s for s in STEPS if s in steps]
            self._write(data)
            return data

    def finish(self) -> dict[str, Any]:
        with self._lock:
            data = self._read()
            data["done"] = True
            data["completed"] = list(STEPS)
            self._write(data)
            log.info("setup wizard finished")
            return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.path, json.dumps(data, indent=2) + "\n")
