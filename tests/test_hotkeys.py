# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Global hotkeys (FRS-15). Uses rare combinations; no real key is pressed."""

import time

import pytest

from tamakamo.platform.hotkeys import WindowsHotkeys, parse_combination

RARE = "Ctrl+Alt+Shift+F23"
RARE2 = "Ctrl+Alt+Shift+F24"


@pytest.mark.parametrize(
    ("text", "ok"),
    [("Ctrl+Alt+Space", True), ("Ctrl+Alt+M", True), ("win+shift+f9", True), ("Space", False),
     ("Shift+A", False), ("Ctrl+Nope", False), ("Hyper+X", False)],
)  # fmt: skip
def test_parse(text: str, ok: bool) -> None:
    assert (parse_combination(text) is not None) is ok


def test_bind_press_and_conflict(recording_bus) -> None:  # type: ignore[no-untyped-def]
    pressed: list[str] = []
    first = WindowsHotkeys(recording_bus.bus, pressed.append)
    second = WindowsHotkeys()
    try:
        assert first.bind("stop", RARE) is None
        assert second.bind("stop", RARE) == "taken"  # another holder: refused, reported
        assert second.binding("stop") is None
        assert first.bind("stop", "Ctrl+Nope") == "invalid"
        assert first.binding("stop") == RARE  # the previous binding stays
        assert first.simulate_press("stop")
        deadline = time.monotonic() + 5
        while not pressed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pressed == ["stop"]
        recording_bus.bus.flush()
        commands = recording_bus.of("platform.command")
        assert commands and commands[0].action == "stop" and commands[0].by == "key"
        assert first.bind("stop", RARE2) is None and first.binding("stop") == RARE2
        assert second.bind("stop", RARE) is None  # released by the rebind
    finally:
        first.close()
        second.close()


def test_default_hotkeys_are_valid() -> None:
    from tamakamo.core.settings import default_settings

    hotkeys = default_settings()["hotkeys"]
    assert hotkeys == {"stop": "Ctrl+Alt+S", "pause_listening": "Ctrl+Alt+M"}
    assert all(parse_combination(combo) is not None for combo in hotkeys.values())
