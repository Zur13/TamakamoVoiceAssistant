# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Echo cancellation per output device and the measured echo delay (RUN-11, section 6.13), on synthetic
echo."""

import json
from pathlib import Path

import numpy as np
import pytest

from tamakamo.contracts.input import SAMPLE_RATE
from tamakamo.core.settings import SettingsStore
from tamakamo.input.echo import EchoStage, echo_wanted
from tamakamo.input.echo_delay import EchoPlacements, estimate_delay, place
from tamakamo.input.sources import FileSource

MS = SAMPLE_RATE // 1000


def speech_like(seconds: float, seed: int = 1) -> np.ndarray:
    """Noise in syllable-sized bursts, low-passed: enough like speech for a correlation."""
    rng = np.random.default_rng(seed)
    noise = np.convolve(rng.standard_normal(int(seconds * SAMPLE_RATE)), np.ones(5) / 5, mode="same")
    envelope = np.repeat(rng.uniform(0.0, 1.0, noise.size // 1600 + 1) ** 2, 1600)[: noise.size]
    return (0.3 * noise * envelope).astype(np.float32)


def echoed(played: np.ndarray, delay_ms: float, length: int, gain: float = 0.3) -> np.ndarray:
    """The microphone: the played sound ``delay_ms`` later, a reflection and some room noise."""
    mic = (0.002 * np.random.default_rng(9).standard_normal(length)).astype(np.float32)
    for extra_ms, part in ((0, gain), (11, gain / 3)):
        start = int((delay_ms + extra_ms) * MS)
        end = min(length, start + played.size)
        if end > start:
            mic[start:end] += part * played[: end - start]
    return mic


@pytest.mark.parametrize(("setting", "choice", "form", "wanted"), [
    ("speex", "auto", "speakers", True), ("speex", None, "headphones", False), ("speex", "auto", "headset", False),
    ("speex", "auto", "display", True), ("speex", "auto", "", True), ("speex", "on", "headphones", True),
    ("speex", "off", "speakers", False), ("none", "on", "speakers", False),
])  # fmt: skip
def test_echo_cancellation_follows_the_switch_the_choice_and_the_kind_of_device(
        setting: str, choice: str | None, form: str, wanted: bool) -> None:  # fmt: skip
    assert echo_wanted(setting, choice, form) is wanted


@pytest.mark.parametrize("delay_ms", [8, 92, 310, 700])
def test_the_delay_is_found_in_the_echo(delay_ms: int) -> None:
    played = speech_like(2.0)
    found = estimate_delay(played, echoed(played, delay_ms, 3 * SAMPLE_RATE))
    assert found is not None and abs(found[0] - delay_ms) <= 1.0


def test_no_delay_is_given_without_an_echo() -> None:
    played = speech_like(2.0)
    other = speech_like(3.0, seed=5)  # somebody talking, nothing of the app's sound
    assert estimate_delay(played, other) is None
    assert estimate_delay(np.zeros(2 * SAMPLE_RATE, np.float32), other) is None


def test_the_reference_moves_only_when_the_echo_leaves_the_filter() -> None:
    assert place(92.0, 0.0, 0.0) == (0.0, 0.0)  # inside 20 to 120 ms: left alone
    assert place(300.0, 0.0, 0.0) == (240.0, 0.0)  # late, as a Bluetooth speaker: the reference follows
    assert place(5.0, 0.0, 0.0) == (0.0, 55.0)  # too early to follow: silence before the sound


def test_three_agreeing_playbacks_move_the_reference_and_are_remembered(tmp_path: Path) -> None:
    file = tmp_path / "echo.json"
    placements = EchoPlacements(file)
    for delay in (300.0, 420.0, 305.0, 302.0):  # one stray estimate delays the decision
        assert placements.get("mic", "Speakers").delay_ms is None
        placements.add("mic", "Speakers", delay, 0.0)
    placements.add("mic", "Speakers", 301.0, 0.0)
    stored = placements.get("mic", "Speakers")
    assert stored.delay_ms == 302.0 and stored.offset_ms == 242.0 and stored.pad_ms == 0.0
    assert placements.get("mic", "Headphones").delay_ms is None
    assert EchoPlacements(file).get("mic", "Speakers") == stored
    assert json.loads(file.read_text(encoding="utf-8"))["pairs"][0]["output"] == "Speakers"
    file.write_text("not json", encoding="utf-8")
    assert EchoPlacements(file).get("mic", "Speakers").delay_ms is None


class Subtract:
    frame = 160
    lag = 0

    def process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return mic - ref, mic - ref

    def reset(self) -> None:
        pass


def play(stage: EchoStage, source: FileSource, played: np.ndarray, playback: str) -> tuple[int, list]:  # type: ignore[type-arg]
    """One answer: the player's calls and the microphone read until the sound and its echo are over."""
    pad = stage.started(playback, "Speakers")
    stage.chunk(playback, played)
    frames = []
    for _ in range((played.size + int(1.5 * SAMPLE_RATE)) // 512):
        frames.append(stage.read(0.1))
    stage.stopped(playback, played.size)
    return pad, frames


@pytest.mark.parametrize(("delay_ms", "pad_samples"), [(330, 0), (6, 54 * MS)])
def test_the_stage_measures_the_delay_and_places_the_reference_for_it(delay_ms: int, pad_samples: int) -> None:
    played = speech_like(2.5)
    period = (played.size + int(1.5 * SAMPLE_RATE)) // 512 * 512
    mic = np.zeros(period * 4 + SAMPLE_RATE, np.float32)
    for number in range(4):
        # The fourth answer comes after the pad the stage asks for, as the player would play it.
        late = delay_ms + (pad_samples / MS if number == 3 else 0)
        one = echoed(played, late, period)
        mic[number * period : (number + 1) * period] += one
    source = FileSource(samples=mic, tail_s=1.0)
    source.device = "mic"
    placements = EchoPlacements(None)

    class Clock:
        def now(self) -> float:
            return 0.0

    stage = EchoStage(source, Clock(), Subtract(), placements=placements, background=lambda work: work())  # type: ignore[arg-type]
    for number in range(3):
        assert play(stage, source, played, f"p{number}")[0] == 0
    stored = placements.get("mic", "Speakers")
    assert stored.delay_ms is not None and abs(stored.delay_ms - delay_ms) <= 1.0
    pad, frames = play(stage, source, played, "p3")
    assert abs(pad - pad_samples) <= MS
    lead = (stored.delay_ms + stored.pad_ms) - stored.offset_ms
    assert 20.0 <= lead <= 120.0  # the echo now comes where the filter can follow it


def test_the_choice_per_device_is_kept_in_the_settings_file(tmp_path: Path) -> None:
    from tamakamo.core.bus import EventBus
    from tamakamo.core.clock import SessionClock

    bus = EventBus(SessionClock())
    try:
        store = SettingsStore(tmp_path / "settings.yaml", bus)
        store.load()
        name = "Speakers (2- Realtek(R) Audio v1.0): #1"
        assert store.update({"audio.echo_devices": {name: "off", "Headphones (X)": "on"}}) == []
        again = SettingsStore(tmp_path / "settings.yaml", bus)
        again.load()
        assert again.get("audio.echo_devices") == {name: "off", "Headphones (X)": "on"}
        assert again.update({"audio.echo_devices": {name: "off"}}) == []  # back to automatic: the entry goes
        third = SettingsStore(tmp_path / "settings.yaml", bus)
        third.load()
        assert third.get("audio.echo_devices") == {name: "off"}
        assert again.update({"audio.echo_devices": {name: "sometimes"}}) != []
    finally:
        bus.close()
