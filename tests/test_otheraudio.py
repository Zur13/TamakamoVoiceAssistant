# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Other apps' sound during a request (RUN-13, D30, section 6.14, V17).

The controller and the driver run on test backends; one live test (``TAMAKAMO_LIVE_AUDIO=1``) ducks only
the audio session of a child process that plays silence, never the user's own apps.
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tamakamo.app.ducking import DuckingDriver
from tamakamo.contracts.events import (
    AudioDevicesChanged,
    InputState,
    RequestFinished,
    RequestStageChanged,
    SpeechState,
)
from tamakamo.platform.otheraudio import SystemOtherAudio


@dataclass
class FakeSession:
    key: str
    exe: str
    pid: int
    device: str
    level: float = 1.0
    log: list = field(default_factory=list)  # type: ignore[type-arg]

    def volume(self) -> float:
        return self.level

    def set_volume(self, value: float) -> None:
        self.log.append(value)
        self.level = value


class FakeSessions:
    def __init__(self, *sessions: FakeSession) -> None:
        self.all = list(sessions)
        self.file: Path | None = None
        self.file_seen_before_change: list[bool] = []

    def sessions(self, devices):  # type: ignore[no-untyped-def]
        named = {d for d in devices if d}
        out = [s for s in self.all if (None in devices and s.device == "Default") or s.device in named]
        if self.file is not None:
            for s in out:
                original = s.set_volume

                def watched(value: float, s=s, original=original) -> None:  # type: ignore[no-untyped-def]
                    self.file_seen_before_change.append(self.file.exists())  # type: ignore[union-attr]
                    original(value)

                s.set_volume = watched  # type: ignore[method-assign]
        return out


class FakeMedia:
    def __init__(self) -> None:
        self.playing = {"browser", "player"}
        self.paused: set[str] = set()
        self.played: list[list[str]] = []

    def pause_playing(self) -> list[str]:
        ids = sorted(self.playing)
        self.paused |= self.playing
        self.playing = set()
        return ids

    def play_paused(self, ids: list[str]) -> None:
        self.played.append([i for i in ids if i in self.paused])


def controller(tmp_path: Path, *sessions: FakeSession, media: FakeMedia | None = None) -> tuple[SystemOtherAudio, FakeSessions]:
    backend = FakeSessions(*sessions)
    backend.file = tmp_path / "ducking.json"
    return SystemOtherAudio(tmp_path / "ducking.json", backend, media or FakeMedia(), com=False), backend


def test_duck_saves_first_then_lowers_and_restores(tmp_path: Path) -> None:
    music = FakeSession("k1", r"C:\apps\music.exe", 10, "Default", 0.8)
    browser = FakeSession("k2", r"C:\apps\browser.exe", 11, "Default", 1.0)
    other, backend = controller(tmp_path, music, browser)
    other.lower("duck", 0.2, None)
    assert abs(music.level - 0.16) < 1e-9 and abs(browser.level - 0.2) < 1e-9
    assert all(backend.file_seen_before_change)  # ducking.json is written before the first change
    saved = json.loads((tmp_path / "ducking.json").read_text(encoding="utf-8"))
    assert {s["key"]: s["original"] for s in saved["sessions"]} == {"k1": 0.8, "k2": 1.0}
    other.restore()
    assert music.level == 0.8 and browser.level == 1.0
    assert not (tmp_path / "ducking.json").exists()
    other.close()


def test_a_volume_the_user_changed_is_kept(tmp_path: Path) -> None:
    music = FakeSession("k1", "music.exe", 10, "Default", 1.0)
    other, _ = controller(tmp_path, music)
    other.lower("duck", 0.2, None)
    music.level = 0.5  # the user moves the slider during the request
    other.restore()
    assert music.level == 0.5
    other.close()


def test_sessions_created_meanwhile_are_lowered(tmp_path: Path) -> None:
    first = FakeSession("k1", "a.exe", 10, "Default", 1.0)
    other, backend = controller(tmp_path, first)
    other.lower("duck", 0.2, None)
    late = FakeSession("k2", "b.exe", 12, "Default", 1.0)
    backend.all.append(late)
    deadline = time.monotonic() + 3
    while late.level == 1.0 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert abs(late.level - 0.2) < 1e-9
    other.restore()
    assert late.level == 1.0
    other.close()


def test_own_process_is_skipped(tmp_path: Path) -> None:
    own = FakeSession("k0", "python.exe", os.getpid(), "Default", 1.0)
    other, _ = controller(tmp_path, own)
    other.lower("duck", 0.2, None)
    assert own.level == 1.0
    other.close()


def test_the_app_output_device_is_ducked_and_released_when_it_leaves(tmp_path: Path) -> None:
    default = FakeSession("k1", "a.exe", 10, "Default", 1.0)
    headset = FakeSession("k2", "b.exe", 11, "Headset (USB)", 1.0)
    other, _ = controller(tmp_path, default, headset)
    other.lower("duck", 0.2, "Headset (USB)")
    assert abs(headset.level - 0.2) < 1e-9 and abs(default.level - 0.2) < 1e-9
    other.lower("duck", 0.2, None)  # the app plays to the Windows default again: only the device set changes
    assert headset.level == 1.0 and abs(default.level - 0.2) < 1e-9
    other.restore()
    assert default.level == 1.0
    other.close()


def test_pause_mode_pauses_media_and_plays_only_what_it_paused(tmp_path: Path) -> None:
    media = FakeMedia()
    session = FakeSession("k1", "browser.exe", 10, "Default", 1.0)
    other, _ = controller(tmp_path, session, media=media)
    other.lower("pause", 0.2, None)
    assert media.paused == {"browser", "player"} and abs(session.level - 0.2) < 1e-9
    media.paused.discard("player")  # the user played it again themselves
    other.restore()
    assert media.played == [["browser"]]
    other.close()


def test_recover_after_a_crash(tmp_path: Path) -> None:
    lowered = FakeSession("old-key", r"C:\apps\music.exe", 10, "Default", 0.16)
    moved = FakeSession("new-key", r"C:\apps\browser.exe", 11, "Default", 0.2)  # restarted: new instance id
    (tmp_path / "ducking.json").write_text(json.dumps({"version": 1, "sessions": [
        {"key": "old-key", "exe": r"C:\apps\music.exe", "device": "Default", "original": 0.8, "lowered": 0.16},
        {"key": "gone", "exe": r"C:\apps\browser.exe", "device": "Default", "original": 1.0, "lowered": 0.2},
    ], "media": ["browser"]}), encoding="utf-8")  # fmt: skip
    other, _ = controller(tmp_path, lowered, moved)
    other.recover()
    assert lowered.level == 0.8 and moved.level == 1.0  # by instance id, else by executable path
    assert not (tmp_path / "ducking.json").exists()
    other.close()


def test_errors_never_raise(tmp_path: Path) -> None:
    class Broken:
        def sessions(self, devices):  # type: ignore[no-untyped-def]
            raise OSError("audio service stopped")

    other = SystemOtherAudio(tmp_path / "ducking.json", Broken(), FakeMedia(), com=False)  # type: ignore[arg-type]
    other.lower("duck", 0.2, None)
    other.restore()
    assert other.last_error() == "OSError"
    other.close()


# --- the driver -----------------------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple] = []  # type: ignore[type-arg]

    def lower(self, mode, duck_level, app_device) -> None:  # type: ignore[no-untyped-def]
        self.calls.append(("lower", mode, duck_level, app_device))

    def restore(self) -> None:
        self.calls.append(("restore",))

    def recover(self) -> None:
        pass

    def last_error(self) -> None:
        return None


SETTINGS = {"audio.other_apps.mode": "duck", "audio.other_apps.duck_level": 0.2}


def driver(bus, device=None, settle=0.2, settings=SETTINGS):  # type: ignore[no-untyped-def]
    other = Recorder()
    d = DuckingDriver(bus, other, lambda key, default=None: settings.get(key, default), lambda: device, settle)
    d.start()
    return d, other


def wait(predicate, timeout=5.0) -> None:  # type: ignore[no-untyped-def]
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        time.sleep(0.02)
    assert predicate()


def test_lowered_from_the_wake_phrase_until_the_answer_ends(recording_bus) -> None:  # type: ignore[no-untyped-def]
    d, other = driver(recording_bus.bus, device="Headset (USB)")
    bus = recording_bus.bus
    bus.publish(InputState("command_window", "ok", False, "r1"))
    bus.publish(InputState("processing", "ok", False, "r1", True))
    bus.publish(InputState("idle", "ok", False))
    bus.publish(RequestStageChanged("r1", "working", speak=True))
    bus.publish(SpeechState(True))
    bus.flush()
    time.sleep(0.4)
    assert other.calls == [("lower", "duck", 0.2, "Headset (USB)")]  # still answering: not restored
    bus.publish(SpeechState(False, until=1.0))
    bus.publish(RequestFinished("r1"))
    wait(lambda: other.calls[-1] == ("restore",))
    assert not d.lowered
    d.close()


def test_a_new_intake_within_the_settle_time_keeps_it_lowered(recording_bus) -> None:  # type: ignore[no-untyped-def]
    d, other = driver(recording_bus.bus, settle=0.5)
    bus = recording_bus.bus
    bus.publish(InputState("command_window", "ok", False, "r1"))
    bus.publish(InputState("idle", "ok", False))
    bus.flush()
    time.sleep(0.2)
    bus.publish(InputState("command_window", "ok", False, "r2"))
    bus.flush()
    time.sleep(0.7)
    assert other.calls == [("lower", "duck", 0.2, None)]  # one lower, no restore in between
    d.close()
    assert other.calls[-1] == ("restore",)  # exit restores at once


def test_mode_none_and_text_requests_never_lower(recording_bus) -> None:  # type: ignore[no-untyped-def]
    d, other = driver(recording_bus.bus, settings={"audio.other_apps.mode": "none"})
    recording_bus.bus.publish(InputState("command_window", "ok", False, "r1"))
    recording_bus.bus.publish(RequestStageChanged("t1", "working", speak=True))
    recording_bus.bus.flush()
    assert other.calls == []
    d.close()


def test_a_device_change_while_lowered_updates_the_device_set(recording_bus) -> None:  # type: ignore[no-untyped-def]
    d, other = driver(recording_bus.bus, device=None)
    bus = recording_bus.bus
    bus.publish(InputState("command_window", "ok", False, "r1"))
    bus.publish(AudioDevicesChanged("output", True))
    bus.flush()
    assert [c[0] for c in other.calls] == ["lower", "lower"]
    d.close()


# --- live: only a child process's own session -----------------------------------------------------

CHILD = """
import os, sounddevice as sd, numpy as np
with sd.OutputStream(samplerate=48000, channels=1, dtype="float32") as s:
    print("ready", os.getpid(), flush=True)  # the venv launcher may run the interpreter as a child
    for _ in range(200):
        s.write(np.zeros(2400, np.float32))
"""


@pytest.mark.skipif(os.environ.get("TAMAKAMO_LIVE_AUDIO") != "1", reason="set TAMAKAMO_LIVE_AUDIO=1")
def test_live_ducks_and_restores_a_real_session(tmp_path: Path) -> None:
    child = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True)  # noqa: S603
    try:
        assert child.stdout is not None
        word, pid_text = child.stdout.readline().split()
        assert word == "ready"
        pid = int(pid_text)
        time.sleep(0.5)
        other = SystemOtherAudio(tmp_path / "ducking.json", include=lambda s: s.pid == pid)
        levels: dict[str, float] = {}

        def probe() -> None:
            sessions = [s for s in other._sessions.sessions({None}) if s.pid == pid]
            levels["now"] = sessions[0].volume() if sessions else -1.0

        other.lower("duck", 0.2, None)
        other._call(probe)
        assert abs(levels["now"] - 0.2) < 0.02, levels
        assert json.loads((tmp_path / "ducking.json").read_text(encoding="utf-8"))["sessions"]
        other.restore()
        other._call(probe)
        assert abs(levels["now"] - 1.0) < 0.02, levels
        other.close()
    finally:
        child.kill()
