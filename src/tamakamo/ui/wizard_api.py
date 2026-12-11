# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Page API of the setup wizard (FRS-1 ... FRS-11, architecture 6.1).

The wizard is the settings page in a fixed order of steps, so every step stays available later in
settings (FRS-11). This module keeps the progress and says what blocks a step: only a missing
microphone or lack of disk space blocks the system step (FRS-2), and the wake phrase step needs samples
once listening runs (FRS-7). The language model step can be skipped (FRS-6, FRS-13).
"""

from pathlib import Path

from tamakamo.core.files import FileError, load_yaml_file
from tamakamo.core.wizard import STEPS, WizardProgress, steps_for
from tamakamo.ui.api import UiApi, _bad, _field
from tamakamo.ui.server import ApiRequest, ApiResponse, Route

BLOCKING_ITEMS = ("disk", "microphone_permission", "microphone")
EXAMPLES_FILE = Path(__file__).with_name("check_examples.yaml")
SKIPPABLE = ("llm",)


class WizardApi:
    def __init__(self, api: UiApi) -> None:
        self.api = api
        self.b = api.b

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/wizard", self.state),
            ("PUT", "/api/wizard/step", self.mark),
            ("POST", "/api/wizard/finish", self.finish),
        ]

    def _progress(self) -> WizardProgress:
        if self.b.wizard is None:
            raise RuntimeError("wizard progress not wired")
        return self.b.wizard

    def _blocked(self) -> dict[str, str]:
        """Steps that cannot be completed now, with the reason code."""
        blocked: dict[str, str] = {}
        try:
            items = self.b.system_check().get("items", [])
        except Exception:  # noqa: BLE001 - a failing check never blocks the wizard
            items = []
        failed = [i["id"] for i in items if i.get("status") == "failed" and i.get("id") in BLOCKING_ITEMS]
        if failed:
            blocked["system"] = failed[0]
        inp = self.b.input
        if inp is not None and not inp.samples():
            blocked["wake"] = "no_samples"
        return blocked

    def _examples(self) -> dict[str, str]:
        """The spoken check's data in the first data language (English when it has none)."""
        try:
            examples = (load_yaml_file(EXAMPLES_FILE).data or {}).get("examples") or {}
        except (FileError, OSError):
            examples = {}
        language = (self.b.settings.get("languages.data", ["en"]) or ["en"])[0]
        return dict(examples.get(language) or examples.get("en") or {"echo": "one two three", "question": "what time is it"})

    def state(self, _: ApiRequest) -> ApiResponse:
        data = self._progress().state()
        return ApiResponse(body={
            "steps": steps_for(tuple(self.b.pipeline_capabilities)), "completed": data["completed"], "done": data["done"],
            "blocked": self._blocked(), "skippable": list(SKIPPABLE), "listening": self.b.input is not None,
            "examples": self._examples(),
        })  # fmt: skip

    def mark(self, request: ApiRequest) -> ApiResponse:
        step = _field(request, "step", str)
        completed = _field(request, "completed", bool)
        if step not in STEPS or completed is None:
            return _bad("step")
        reason = self._blocked().get(step)
        if completed and reason is not None and step not in SKIPPABLE:
            return ApiResponse(409, {"error": "blocked", "reason": reason})
        self._progress().mark(step, completed)
        return self.state(request)

    def finish(self, request: ApiRequest) -> ApiResponse:
        self._progress().finish()
        return self.state(request)


