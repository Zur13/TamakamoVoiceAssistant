# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Setup wizard (FRS-1 ... FRS-11): progress, blocked steps, the spoken check's events and the state."""

import http.client
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tamakamo.contracts.common import RequestData
from tamakamo.contracts.events import RequestReceived, ResultDone, ResultError, SpeechDone
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.wizard import STEPS, WizardProgress, steps_for
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_ui import Client, FakeSettings
from test_ui_settings import SampleInput


def test_progress_is_kept_and_a_damaged_file_starts_again(tmp_path: Path) -> None:
    progress = WizardProgress(tmp_path / "wizard.json")
    assert progress.state() == {"version": 1, "completed": [], "done": False}
    progress.mark("audio")
    progress.mark("interface")
    assert WizardProgress(tmp_path / "wizard.json").state()["completed"] == ["interface", "audio"]  # in step order
    progress.mark("audio", completed=False)
    assert progress.state()["completed"] == ["interface"]
    with pytest.raises(ValueError):
        progress.mark("made_up")
    assert progress.finish()["done"] and progress.done and progress.state()["completed"] == list(STEPS)
    (tmp_path / "wizard.json").write_text("{broken", encoding="utf-8")
    assert not progress.done


def test_steps_follow_the_pipeline_capabilities() -> None:
    assert steps_for(("wake_samples", "closed_command_list")) == list(STEPS)
    assert "wake" not in steps_for(("closed_command_list",)) and "commands" not in steps_for(())  # push-to-talk (6.8)


@dataclass
class Rig:
    server: UiServer
    bus: EventBus
    progress: WizardProgress
    system: dict[str, Any]
    input: SampleInput
    backends: UiBackends = field(repr=False, default=None)  # type: ignore[assignment]

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        headers = {"X-Tamakamo-Token": self.server.token, "Content-Type": "application/json"}
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        return response.status, data


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[Rig]:
    bus = EventBus(SessionClock())
    settings, inp = FakeSettings(), SampleInput()
    system: dict[str, Any] = {"items": [{"id": "disk", "status": "ok"}]}
    progress = WizardProgress(tmp_path / "wizard.json")
    backends = UiBackends(bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
                          strings=lambda lang: {}, text=lambda key, lang: key, app_state=lambda: "idle", missing=lambda: [],
                          input=inp, wizard=progress, system_check=lambda: system)  # type: ignore[arg-type]  # fmt: skip
    api = UiApi(backends)
    hub = PageHub(bus, api)
    hub.start()
    server = UiServer(all_routes(api), hub.serve, port=0)
    server.start()
    try:
        yield Rig(server, bus, progress, system, inp, backends)
    finally:
        server.stop()
        hub.close()
        bus.close()


def test_the_wizard_walks_its_steps_and_finishes(rig: Rig) -> None:
    body = rig.call("GET", "/api/wizard")[1]
    assert body["steps"] == list(STEPS) and body["completed"] == [] and body["done"] is False and body["skippable"] == ["llm"]
    assert rig.call("GET", "/api/state")[1]["wizard_done"] is False  # the main screen offers to resume (FRS-1)
    assert rig.call("PUT", "/api/wizard/step", {"step": "interface", "completed": True})[1]["completed"] == ["interface"]
    assert rig.call("PUT", "/api/wizard/step", {"step": "nope", "completed": True})[0] == 400
    assert rig.call("POST", "/api/wizard/finish", {})[1]["done"] is True
    assert rig.call("GET", "/api/state")[1]["wizard_done"] is True


def test_only_a_missing_microphone_or_disk_space_blocks(rig: Rig) -> None:
    rig.system["items"] = [{"id": "cpu", "status": "warning"}, {"id": "gpu", "status": "warning"}]
    assert rig.call("PUT", "/api/wizard/step", {"step": "system", "completed": True})[0] == 200
    rig.system["items"] = [{"id": "disk", "status": "failed"}]
    status, body = rig.call("PUT", "/api/wizard/step", {"step": "system", "completed": True})
    assert status == 409 and body["reason"] == "disk"


def test_the_wake_step_needs_a_sample_once_listening_runs(rig: Rig) -> None:
    rig.input.stored = []
    status, body = rig.call("PUT", "/api/wizard/step", {"step": "wake", "completed": True})
    assert status == 409 and body["reason"] == "no_samples"
    assert rig.call("PUT", "/api/wizard/step", {"step": "llm", "completed": True})[0] == 200  # skippable (FRS-13)
    rig.backends.input = None  # listening not configured yet: nothing to record with
    assert rig.call("PUT", "/api/wizard/step", {"step": "wake", "completed": True})[0] == 200


def test_the_spoken_check_sees_stages_but_never_text(rig: Rig) -> None:
    port = rig.server.port
    client = Client(port, f"tamakamo, token.{rig.server.token}", origin=f"http://127.0.0.1:{port}")
    try:
        for _ in range(3):
            client.receive()
        rig.bus.publish(RequestReceived("r1", "voice", "echo", RequestData("my secret words", "en")))
        rig.bus.publish(ResultDone("r1"))
        rig.bus.publish(SpeechDone("r1"))
        rig.bus.publish(RequestReceived("r2", "voice", "question", RequestData("", "en", error="timeout")))
        rig.bus.publish(ResultError("r2", "llm_unavailable"))
        seen = [client.until("request") for _ in range(5)]
    finally:
        client.close()
    assert seen[0] == {"type": "request", "kind": "received", "request_id": "r1", "command_id": "echo", "aborted": None,
                       "data": True, "data_error": None}  # fmt: skip
    assert [m["kind"] for m in seen] == ["received", "done", "spoken", "received", "error"]
    assert seen[3]["data"] is False and seen[3]["data_error"] == "timeout" and seen[4]["code"] == "llm_unavailable"
    assert "my secret words" not in json.dumps(seen)


def test_the_spoken_check_examples_follow_the_first_data_language(rig: Rig) -> None:
    """The data is recognised in the data language, so the example is in it, not in the interface language."""
    assert rig.call("GET", "/api/wizard")[1]["examples"] == {"echo": "one two three", "question": "what is the capital of France"}
    rig.backends.settings.data["languages.data"] = ["ru", "en"]  # type: ignore[attr-defined]
    assert rig.call("GET", "/api/wizard")[1]["examples"]["echo"] == "раз два три"
    rig.backends.settings.data["languages.data"] = ["xx"]  # type: ignore[attr-defined]
    assert rig.call("GET", "/api/wizard")[1]["examples"]["echo"] == "one two three"  # English when none ships
