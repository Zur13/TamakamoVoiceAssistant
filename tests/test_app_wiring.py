# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The composition root without models or devices (FRS-12, CMD-7, RUN-1)."""

import json
import time
from pathlib import Path

from tamakamo.app.wiring import App, AppOptions
from tamakamo.contracts.events import PlatformCommand
from tamakamo.core.paths import AppPaths
from voice_loop import FakePlayer, FakeSynth

ROOT = Path(__file__).resolve().parents[1]


class NoOtherAudio:
    """Never touches the user's real audio sessions during tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def lower(self, mode, duck_level, app_device) -> None:  # type: ignore[no-untyped-def]
        self.calls.append(f"lower:{mode}")

    def restore(self) -> None:
        self.calls.append("restore")

    def recover(self) -> None:
        self.calls.append("recover")

    def last_error(self) -> None:
        return None


def wait_for(predicate, timeout: float = 10.0) -> None:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    while time.monotonic() < end and not predicate():
        time.sleep(0.02)
    assert predicate()


def test_without_the_minimum_the_app_is_not_configured_and_text_still_works(tmp_path: Path) -> None:
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    app = App(AppOptions(paths, catalog_file=tmp_path / "none.json", models_dir=tmp_path / "models",
                         player=FakePlayer(FakeSynth()), other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip
    app.start()
    try:
        assert app.voice is None
        assert app.app_state.current() == "not_configured"
        assert paths.settings_file.is_file() and paths.commands_file.is_file()  # created with the built-ins
        rid = app.text.submit("echo", "hello", "en")  # type: ignore[union-attr]
        log = paths.logs_dir / "tamakamo.jsonl"

        def responses() -> list[dict]:
            if not log.exists():
                return []
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            return [r for r in rows if r["kind"] == "result.say" and r.get("request_id") == rid]

        wait_for(lambda: bool(responses()))
        assert responses()[0]["standard"] == "not_ready"  # no voice installed for English (CMD-7)
        app.bus.publish(PlatformCommand("stop", "key"))
        app.bus.flush()
    finally:
        app.stop()
