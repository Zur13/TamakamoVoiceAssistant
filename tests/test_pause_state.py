# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The listening pause reaches the application state, so the tray and the main screen show it (RUN-1,
RUN-2): also a pause while waiting for the wake phrase, which the pipeline ends silently."""

from pathlib import Path

from tamakamo.app.wiring import AppStateTracker
from test_pipeline import audio
from test_wake_samples import Rig, TimedDetector


def test_a_pause_while_waiting_is_announced_and_resume_clears_it(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    rig = Rig(recording_bus.bus, audio(8.0, []), TimedDetector([]), tmp_path)
    tracker = AppStateTracker(recording_bus.bus, configured=lambda: True)
    tracker.start()
    with rig:
        recording_bus.bus.flush()
        assert tracker.current() == "idle"
        rig.voice.set_paused(True)
        recording_bus.bus.flush()
        assert recording_bus.of("input.state")[-1].paused is True
        assert tracker.current() == "paused"
        assert [e.state for e in recording_bus.of("app.state")][-1] == "paused"  # the tray follows app.state
        rig.voice.set_paused(False)
        recording_bus.bus.flush()
        assert tracker.current() == "idle" and recording_bus.of("input.state")[-1].paused is False
