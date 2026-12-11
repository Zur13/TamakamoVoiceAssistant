# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Autostart, single instance and tray (INS-9, AC-17, V8, RUN-5, RUN-12).

Autostart runs on a scratch key under ``HKCU\\Software``, never on the real ``Run`` key. The live tray
test shows an icon for a moment, so it runs only with ``TAMAKAMO_TEST_TRAY=1``.
"""

import os
import time
import uuid
import winreg
from collections.abc import Iterator

import pytest

from tamakamo.contracts.events import PlatformCommand
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.platform.autostart import WindowsAutostart
from tamakamo.platform.instance import SingleInstance, open_uri
from tamakamo.platform.tray import _make_icon, _user32, icon_pixels


@pytest.fixture
def scratch() -> Iterator[str]:
    base = rf"Software\TamakamoTest-{uuid.uuid4().hex[:8]}"
    yield base
    for sub in (r"\Approved", r"\Run", ""):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, base + sub)
        except FileNotFoundError:
            pass


def test_autostart_follows_what_windows_records(scratch: str) -> None:
    """V8: on, disabled in Task Manager, then off; the next test covers an entry removed outside the app."""
    autostart = WindowsAutostart(lambda: '"C:\\Apps\\Tamakamo\\pythonw.exe" -m tamakamo',
                                 run_key=scratch + r"\Run", approved_key=scratch + r"\Approved")  # fmt: skip
    assert autostart.state().reason == "no_entry"
    autostart.set(True)
    assert autostart.state().enabled
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, scratch + r"\Run") as key:
        assert winreg.QueryValueEx(key, "Tamakamo")[0] == '"C:\\Apps\\Tamakamo\\pythonw.exe" -m tamakamo'
    # Task Manager disables it: an odd first byte plus the time of the change (AC-17)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, scratch + r"\Approved") as key:
        winreg.SetValueEx(key, "Tamakamo", 0, winreg.REG_BINARY, bytes([3]) + bytes(11))
    state = autostart.state()
    assert not state.enabled and state.reason == "disabled_by_user"
    autostart.set(True)  # the user's own switch on the General page clears the mark
    assert autostart.state().enabled
    autostart.set(False)
    assert autostart.state().reason == "no_entry"
    autostart.set(False)  # already off: no error


def test_a_deleted_entry_is_reported_as_off(scratch: str) -> None:
    autostart = WindowsAutostart(lambda: "x", run_key=scratch + r"\Run", approved_key=scratch + r"\Approved")
    autostart.set(True)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, scratch + r"\Run", 0, winreg.KEY_SET_VALUE) as key:
        winreg.DeleteValue(key, "Tamakamo")  # removed outside the app
    assert autostart.state().reason == "no_entry"


def test_a_second_instance_sees_the_first() -> None:
    name = f"Local\\Tamakamo.Test.{uuid.uuid4().hex}"
    first = SingleInstance(name)
    second = SingleInstance(name)
    try:
        assert first.first and not second.first
    finally:
        second.close()
        first.close()
    again = SingleInstance(name)
    assert again.first
    again.close()


def test_only_the_apps_own_addresses_open() -> None:
    assert not open_uri("https://example.com/")
    assert not open_uri("file:///C:/Windows/notepad.exe")
    assert not open_uri("http://127.0.0.1.evil.example/")


def test_icons_are_drawn_per_state() -> None:
    pixels = icon_pixels(16, (46, 139, 87))
    assert len(pixels) == 16 * 16 * 4
    assert pixels[3] == 0  # a transparent corner
    centre = (8 * 16 + 8) * 4
    assert pixels[centre : centre + 4] == bytes([255, 255, 255, 255])  # the white dot
    hollow = icon_pixels(16, (150, 150, 150), hollow=True)
    assert hollow[centre + 3] == 0  # a ring: the middle is transparent
    icon = _make_icon(16, pixels)
    assert icon
    _user32.DestroyIcon(icon)


@pytest.mark.skipif(os.environ.get("TAMAKAMO_TEST_TRAY") != "1", reason="shows a tray icon; set TAMAKAMO_TEST_TRAY=1")
def test_live_tray_icon_and_second_start() -> None:
    from tamakamo.platform.instance import ask_running_instance_to_open_main
    from tamakamo.platform.tray import WindowsTray, find_tray_window

    bus = EventBus(SessionClock())
    commands: list[PlatformCommand] = []
    bus.subscribe("test", {"platform.command": commands.append})
    tray = WindowsTray(bus, label=lambda key: key, paused=lambda: False)
    try:
        assert find_tray_window() is not None
        for state in ("idle", "recording", "processing", "speaking", "paused", "error", "not_configured"):
            tray.show_state(state)  # type: ignore[arg-type]
        assert ask_running_instance_to_open_main()
        deadline = time.monotonic() + 5
        while not commands and time.monotonic() < deadline:
            bus.flush(0.2)
        assert commands == [PlatformCommand("open_main", "tray")]
    finally:
        tray.close()
        bus.close()
    assert find_tray_window() is None
