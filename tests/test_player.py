# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The player (D31, sections 5.2 and 6.11 item 2) against a fake host and fake streams; no sound plays.

The live test at the end plays a quiet tone and runs only with ``TAMAKAMO_LIVE_AUDIO=1``.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tamakamo.contracts.common import DeviceStatus
from tamakamo.output import player as player_module
from tamakamo.output.player import REF_RATE, Player, resample

BLOCK = 480  # 10 ms at 48 kHz


class FakeHost:
    """``AudioHost`` over a dict of output endpoints (name -> PortAudio index)."""

    def __init__(self, outputs: dict[str, int], default: str | None) -> None:
        self.outputs = dict(outputs)
        self.default = default
        self.holders: list[Any] = []
        self.reinits = 0
        self.lock = threading.RLock()

    def devices(self) -> list[Any]:
        return []

    def device_index(self, kind: str, name: str | None) -> tuple[int, str, bool] | None:
        assert kind == "output"
        if name is None:
            if self.default in self.outputs:
                return self.outputs[self.default], self.default, True  # type: ignore[return-value]
            return None
        if name in self.outputs:
            return self.outputs[name], name, name == self.default
        return None

    def subscribe(self, holder: Any) -> None:
        self.holders.append(holder)

    def reinitialize(self) -> None:
        self.reinits += 1
        for holder in self.holders:
            holder.close_streams()
        for holder in self.holders:
            holder.reopen_streams()


class FakeStream:
    """Calls the callback from its own thread, about ten times faster than real time."""

    def __init__(self, index: int, callback: Callable[..., None], finished: Callable[[], None], *,
                 rate: int, channels: int, latency: float, paused: bool, dac_delay: float) -> None:  # fmt: skip
        self.index = index
        self.samplerate = float(rate)
        self.channels = channels
        self.latency = latency
        self._callback = callback
        self._finished = finished
        self._dac_delay = dac_delay
        self.blocks: list[np.ndarray] = []
        self.paused = threading.Event()
        if paused:
            self.paused.set()
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.started = self.aborted = self.closed = False

    def start(self) -> None:
        self.started = True
        self._thread.start()

    def abort(self) -> None:
        self.aborted = True
        self._halt.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(2)

    def close(self) -> None:
        self.closed = True

    def end(self) -> None:
        """The device disappeared: no more callbacks, then PortAudio's finished callback."""
        self._halt.set()
        self._thread.join(2)
        self._finished()

    @property
    def block_index(self) -> int:
        return len(self.blocks)

    def output(self) -> np.ndarray:
        if not self.blocks:
            return np.zeros((0, self.channels), np.float32)
        return np.concatenate(self.blocks)

    def _run(self) -> None:
        clock = 5.0
        while not self._halt.is_set():
            if self.paused.is_set():
                time.sleep(0.001)
                continue
            out = np.full((BLOCK, self.channels), 7.0, dtype=np.float32)  # garbage the callback must clear
            info = SimpleNamespace(outputBufferDacTime=clock + self._dac_delay, currentTime=clock)
            self._callback(out, BLOCK, info, 0)
            self.blocks.append(out.copy())
            clock += BLOCK / self.samplerate
            time.sleep(0.001)


class FakeFactory:
    def __init__(self, rates: dict[int, int] | None = None, channels: dict[int, int] | None = None) -> None:
        self.rates = rates or {}
        self.channels = channels or {}
        self.fail: set[int] = set()
        self.paused = False
        self.dac_delay = 0.0
        self.streams: list[FakeStream] = []

    def __call__(self, index: int, callback: Callable[..., None], finished: Callable[[], None]) -> FakeStream:
        if index in self.fail:
            raise RuntimeError("Error opening OutputStream: Invalid device [PaErrorCode -9996]", -9996)
        stream = FakeStream(index, callback, finished, rate=self.rates.get(index, 48000),
                            channels=self.channels.get(index, 2), latency=0.01, paused=self.paused,
                            dac_delay=self.dac_delay)  # fmt: skip
        self.streams.append(stream)
        return stream


class Listener:
    """``PlaybackListener`` that records everything; ``pad`` is returned by ``started``."""

    def __init__(self, pad: int = 0, factory: FakeFactory | None = None) -> None:
        self.pad = pad
        self.factory = factory
        self.events: list[tuple[Any, ...]] = []
        self.start_blocks: list[int] = []
        self.lock = threading.Lock()

    def started(self, playback_id: str, device: str, device_time: float | None = None) -> int:
        with self.lock:
            self.events.append(("started", playback_id, device, device_time))
            if self.factory is not None:
                self.start_blocks.append(self.factory.streams[-1].block_index)
        return self.pad

    def chunk(self, playback_id: str, samples: np.ndarray) -> None:
        with self.lock:
            self.events.append(("chunk", playback_id, np.array(samples, dtype=np.float32)))

    def stopped(self, playback_id: str, played: int) -> None:
        with self.lock:
            self.events.append(("stopped", playback_id, played))

    def playbacks(self) -> list[dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self.lock:
            for event in self.events:
                entry = out.setdefault(event[1], {"id": event[1], "chunks": [], "stopped": None})
                if event[0] == "started":
                    entry["device"] = event[2]
                    entry["device_time"] = event[3]
                elif event[0] == "chunk":
                    entry["chunks"].append(event[2])
                else:
                    entry["stopped"] = event[2]
        for entry in out.values():
            entry["reference"] = np.concatenate(entry["chunks"]) if entry["chunks"] else np.zeros(0, np.float32)
        return list(out.values())


def cosine(rate: int, seconds: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (amp * np.cos(2 * np.pi * freq * t)).astype(np.float32)


def first_nonzero(x: np.ndarray) -> int:
    return int(np.flatnonzero(x)[0])


def last_nonzero(x: np.ndarray) -> int:
    return int(np.flatnonzero(x)[-1])


@pytest.fixture
def rig() -> Any:
    host = FakeHost({"Speakers (Realtek)": 3, "Headphones (USB)": 5}, default="Speakers (Realtek)")
    factory = FakeFactory()
    setting: dict[str, Any] = {"value": "auto"}
    changes: list[DeviceStatus] = []
    player = Player(host, lambda: setting["value"], stream_factory=factory, linger_s=60.0,
                    on_device_change=changes.append)  # fmt: skip
    host.subscribe(player)
    listener = Listener(factory=factory)
    player.subscribe(listener)
    yield SimpleNamespace(host=host, factory=factory, setting=setting, player=player, listener=listener, changes=changes)
    player.close()


def play_in_thread(player: Player, samples: np.ndarray, rate: int) -> tuple[threading.Thread, dict[str, Any], threading.Event]:
    started = threading.Event()
    result: dict[str, Any] = {}

    def run() -> None:
        result["ok"] = player.play(samples, rate, started.set)
        result["at"] = time.monotonic()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result, started


# --- playing -------------------------------------------------------------------------------------------


def test_plays_to_the_end_and_feeds_the_reference(rig: Any) -> None:
    sound = cosine(22050, 0.2)
    starts: list[int] = []
    assert rig.player.play(sound, 22050, lambda: starts.append(1)) is True
    assert starts == [1]
    (stream,) = rig.factory.streams
    assert stream.index == 3 and stream.started and not stream.aborted  # stays open while lingering
    out = stream.output()
    expected = np.clip(resample(sound, 22050, 48000), -1, 1)
    assert expected.size == 9600
    i0 = first_nonzero(out[:, 0])
    assert i0 % BLOCK == 0  # the sound starts with the block the device took first
    np.testing.assert_allclose(out[i0 : i0 + expected.size, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    assert not out[i0 + expected.size :].any() and not out[:i0].any()
    (playback,) = rig.listener.playbacks()
    assert playback["device"] == "Speakers (Realtek)"
    assert playback["device_time"] is None  # no clock given
    reference = resample(sound, 22050, REF_RATE)
    np.testing.assert_allclose(playback["reference"], reference, atol=1e-6)
    assert playback["stopped"] == reference.size
    assert rig.player.device() == DeviceStatus("Speakers (Realtek)", True, False)


def test_a_cue_at_16_khz_and_consecutive_sounds_share_the_stream(rig: Any) -> None:
    cue = cosine(16000, 0.05, 1500.0)
    assert rig.player.play(cue, 16000, lambda: None)
    assert rig.player.play(cue, 16000, lambda: None)
    assert len(rig.factory.streams) == 1
    playbacks = rig.listener.playbacks()
    assert len(playbacks) == 2 and playbacks[0]["id"] != playbacks[1]["id"]
    for playback in playbacks:
        np.testing.assert_allclose(playback["reference"], cue, atol=1e-7)  # 16 kHz: the reference is the cue
        assert playback["stopped"] == cue.size


def test_the_pad_plays_first_and_is_not_part_of_the_reference(rig: Any) -> None:
    rig.listener.pad = 100  # 16 kHz samples -> 300 device frames
    sound = cosine(22050, 0.1)
    assert rig.player.play(sound, 22050, lambda: None)
    out = rig.factory.streams[0].output()[:, 0]
    start = rig.listener.start_blocks[0] * BLOCK
    assert not out[start : start + 300].any()
    assert first_nonzero(out) == start + 300
    expected = resample(sound, 22050, 48000)
    np.testing.assert_allclose(out[start + 300 : start + 300 + expected.size], expected, atol=1e-6)
    (playback,) = rig.listener.playbacks()
    assert playback["reference"].size == resample(sound, 22050, REF_RATE).size == playback["stopped"]


def test_mono_goes_to_the_front_pair_of_a_surround_device() -> None:
    host = FakeHost({"Surround": 1}, "Surround")
    factory = FakeFactory(channels={1: 6})
    player = Player(host, stream_factory=factory, linger_s=60.0)
    try:
        assert player.play(cosine(48000, 0.05), 48000, lambda: None)
        out = factory.streams[0].output()
        assert out[:, 0].any() and np.array_equal(out[:, 0], out[:, 1])
        assert not out[:, 2:].any()
    finally:
        player.close()


def test_device_time_is_session_time_plus_the_dac_delay() -> None:
    host = FakeHost({"Speakers": 1}, "Speakers")
    factory = FakeFactory()
    factory.dac_delay = 0.02
    clock = SimpleNamespace(now=lambda: 100.0)
    player = Player(host, stream_factory=factory, clock=clock, linger_s=60.0)
    listener = Listener()
    player.subscribe(listener)
    try:
        assert player.play(cosine(16000, 0.03), 16000, lambda: None)
        assert listener.playbacks()[0]["device_time"] == pytest.approx(100.02)
    finally:
        player.close()


# --- stop ----------------------------------------------------------------------------------------------


def test_stop_cuts_at_once_with_a_short_fade(rig: Any) -> None:
    sound = cosine(22050, 5.0)
    thread, result, started = play_in_thread(rig.player, sound, 22050)
    assert started.wait(2)
    time.sleep(0.03)
    t0 = time.monotonic()
    rig.player.stop()
    thread.join(2)
    assert result["ok"] is False
    assert result["at"] - t0 < 0.1
    out = rig.factory.streams[0].output()[:, 0]
    last = last_nonzero(out)
    assert last - first_nonzero(out) < 5.0 * 48000 * 0.5  # cut well before the end
    assert abs(out[last]) < 0.01  # faded out, no click
    (playback,) = rig.listener.playbacks()
    assert playback["stopped"] == playback["reference"].size
    assert abs(playback["reference"][-1]) < 0.01


def test_stop_before_the_device_takes_a_block() -> None:
    host = FakeHost({"Speakers": 1}, "Speakers")
    factory = FakeFactory()
    factory.paused = True  # the stream opens but never calls back
    player = Player(host, stream_factory=factory, linger_s=60.0)
    listener = Listener()
    player.subscribe(listener)
    starts: list[int] = []
    try:
        thread = threading.Thread(target=lambda: starts.append(player.play(cosine(16000, 1.0), 16000, lambda: starts.append(-1))))
        thread.start()
        deadline = time.monotonic() + 2
        while not factory.streams and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.02)
        t0 = time.monotonic()
        player.stop()
        thread.join(2)
        assert starts == [False]
        assert time.monotonic() - t0 < 0.5
        assert listener.events == []
    finally:
        player.close()


def test_stop_without_a_sound_does_not_touch_the_next_one(rig: Any) -> None:
    rig.player.stop()
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is True


# --- device choice, fallback and re-initialisation -------------------------------------------------------


def test_a_chosen_device_plays_and_is_reported(rig: Any) -> None:
    rig.setting["value"] = {"name": "Headphones (USB)", "hostapi": "Windows WASAPI"}
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    assert rig.factory.streams[0].index == 5
    assert rig.player.device() == DeviceStatus("Headphones (USB)", False, False)
    assert rig.listener.playbacks()[0]["device"] == "Headphones (USB)"


def test_a_missing_chosen_device_falls_back_and_returns(rig: Any) -> None:
    rig.setting["value"] = {"name": "Headphones (USB)", "hostapi": "Windows WASAPI"}
    del rig.host.outputs["Headphones (USB)"]
    assert rig.player.device() == DeviceStatus("Speakers (Realtek)", False, True)
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    assert rig.factory.streams[0].index == 3
    assert rig.listener.playbacks()[0]["device"] == "Speakers (Realtek)"
    # plugged in again: the re-initialisation brings the player back to it
    rig.host.outputs["Headphones (USB)"] = 7
    rig.host.reinitialize()
    assert rig.player.device() == DeviceStatus("Headphones (USB)", False, False)
    assert rig.factory.streams[0].aborted and rig.factory.streams[0].closed
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    assert rig.factory.streams[-1].index == 7
    assert rig.changes == [DeviceStatus("Headphones (USB)", False, False)]  # the first resolution is no change


def test_auto_follows_a_new_windows_default(rig: Any) -> None:
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    rig.host.default = "Headphones (USB)"
    rig.host.reinitialize()
    assert rig.player.device() == DeviceStatus("Headphones (USB)", True, False)
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    assert rig.factory.streams[-1].index == 5


def test_no_output_device_at_all(rig: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(player_module, "FAIL_PAUSE_S", 0.01)
    rig.host.outputs.clear()
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.player"):
        assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is False
    assert rig.player.device() == DeviceStatus("", True, False)
    assert "no_output_device" in caplog.text


def test_reinitialisation_under_a_sound_continues_it_on_the_new_device(rig: Any) -> None:
    sound = cosine(22050, 3.0)
    thread, result, started = play_in_thread(rig.player, sound, 22050)
    assert started.wait(2)
    time.sleep(0.05)
    rig.host.default = "Headphones (USB)"
    rig.host.reinitialize()
    thread.join(5)
    assert result["ok"] is True
    first, second = rig.factory.streams
    assert (first.index, second.index) == (3, 5) and first.aborted
    a, b = rig.listener.playbacks()
    assert (a["device"], b["device"]) == ("Speakers (Realtek)", "Headphones (USB)")
    assert a["stopped"] <= a["reference"].size  # buffered audio the abort discarded is not counted
    assert b["stopped"] == b["reference"].size
    # the second playback resumes where the first one was heard to: nothing lost, at most the
    # discarded buffer (the output latency) played twice
    total = a["stopped"] + b["stopped"]
    reference = resample(sound, 22050, REF_RATE).size
    assert reference <= total <= reference + 0.01 * REF_RATE + 10


def test_a_new_rate_after_the_reopen_keeps_the_position() -> None:
    host = FakeHost({"A": 1, "B": 2}, "A")
    factory = FakeFactory(rates={1: 48000, 2: 44100})
    player = Player(host, stream_factory=factory, linger_s=60.0)
    host.subscribe(player)
    try:
        sound = cosine(22050, 2.0)
        thread, result, started = play_in_thread(player, sound, 22050)
        assert started.wait(2)
        time.sleep(0.05)
        host.default = "B"
        host.reinitialize()
        thread.join(5)
        assert result["ok"] is True
        first, second = factory.streams
        heard = (np.count_nonzero(first.output()[:, 0]) - 0.01 * 48000) / 48000 + np.count_nonzero(second.output()[:, 0]) / 44100
        assert heard == pytest.approx(2.0, abs=0.03)
    finally:
        player.close()


def test_reopen_streams_alone_never_leaks_a_stream(rig: Any) -> None:
    thread, result, started = play_in_thread(rig.player, cosine(22050, 1.0), 22050)
    assert started.wait(2)
    rig.player.reopen_streams()
    thread.join(5)
    assert result["ok"] is True
    first, second = rig.factory.streams
    assert first.aborted and first.closed and not second.aborted


def test_reopen_for_a_new_choice_reopens_only_the_player(rig: Any) -> None:
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    rig.setting["value"] = {"name": "Headphones (USB)", "hostapi": "Windows WASAPI"}
    rig.player.reopen()
    assert rig.host.reinits == 0
    assert rig.player.device() == DeviceStatus("Headphones (USB)", False, False)
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None)
    assert rig.factory.streams[-1].index == 5


# --- failures --------------------------------------------------------------------------------------------


def test_a_stream_that_cannot_open_returns_false_with_a_code(rig: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(player_module, "FAIL_PAUSE_S", 0.01)
    rig.factory.fail.add(3)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.player"):
        assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is False
        assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is False
    records = [r for r in caplog.records if "open_failed" in r.getMessage()]
    assert len(records) == 1  # once per failure kind, not per sentence
    assert "-9996" in records[0].getMessage() and "Invalid device" not in records[0].getMessage()
    rig.factory.fail.clear()
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is True


def test_a_host_error_is_logged_with_the_host_code_but_no_text() -> None:
    import sounddevice as sd

    exc = sd.PortAudioError("Unanticipated host error [MME error] Speakers (Room)", -9999, (13, -2004287480, "Speakers"))
    assert player_module._error_code(exc) == "PortAudioError:-9999 host 0x88890008"
    assert player_module._error_code(sd.PortAudioError("Invalid device", -9996)) == "PortAudioError:-9996"
    assert player_module._error_code(sd.PortAudioError("x", -9999, (13, 0, ""))) == "PortAudioError:-9999"


def test_a_failure_pauses_before_returning_so_the_sink_does_not_spin(rig: Any) -> None:
    rig.factory.fail.add(3)
    t0 = time.monotonic()
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is False
    assert time.monotonic() - t0 >= player_module.FAIL_PAUSE_S * 0.9


def test_a_stream_that_ends_by_itself(rig: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(player_module, "FAIL_PAUSE_S", 0.01)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.player"):
        thread, result, started = play_in_thread(rig.player, cosine(22050, 3.0), 22050)
        assert started.wait(2)
        t0 = time.monotonic()
        rig.factory.streams[0].end()
        thread.join(2)
    assert result["ok"] is False and result["at"] - t0 < 0.3
    assert "stream_ended" in caplog.text
    (playback,) = rig.listener.playbacks()
    assert playback["stopped"] is not None
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is True
    assert len(rig.factory.streams) == 2


def test_a_stalled_stream(rig: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(player_module, "STALL_S", 0.15)
    monkeypatch.setattr(player_module, "FAIL_PAUSE_S", 0.01)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.player"):
        thread, result, started = play_in_thread(rig.player, cosine(22050, 3.0), 22050)
        assert started.wait(2)
        rig.factory.streams[0].paused.set()
        thread.join(2)
    assert result["ok"] is False
    assert "stream_stalled" in caplog.text
    assert rig.factory.streams[0].aborted
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is True


def test_a_failing_listener_never_stops_the_sound(rig: Any, caplog: pytest.LogCaptureFixture) -> None:
    class Broken:
        def started(self, playback_id: str, device: str, device_time: float | None = None) -> int:
            raise RuntimeError("boom")

        def chunk(self, playback_id: str, samples: np.ndarray) -> None:
            raise RuntimeError("boom")

        def stopped(self, playback_id: str, played: int) -> None:
            raise RuntimeError("boom")

    rig.player.subscribe(Broken())
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.player"):
        assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is True
    assert "listener_failed" in caplog.text
    assert rig.listener.playbacks()[0]["stopped"] == 800


def test_an_on_start_that_raises_does_not_stop_the_sound(rig: Any) -> None:
    def bad() -> None:
        raise RuntimeError("sink trouble")

    assert rig.player.play(cosine(16000, 0.05), 16000, bad) is True


def test_bad_input_never_raises(rig: Any) -> None:
    assert rig.player.play(np.zeros(0, np.float32), 16000, lambda: None) is True
    assert rig.player.play(cosine(16000, 0.05), 0, lambda: None) is False
    stereo = np.stack([cosine(16000, 0.05), cosine(16000, 0.05)], axis=1)
    assert rig.player.play(stereo, 16000, lambda: None) is True
    assert rig.player.play((cosine(16000, 0.05) * 30000).astype(np.int16), 16000, lambda: None) is True


# --- the stream's life -----------------------------------------------------------------------------------


def test_the_stream_lingers_then_closes_when_idle() -> None:
    host = FakeHost({"Speakers": 1}, "Speakers")
    factory = FakeFactory()
    player = Player(host, stream_factory=factory, linger_s=0.15)
    try:
        assert player.play(cosine(16000, 0.05), 16000, lambda: None)
        assert player.play(cosine(16000, 0.05), 16000, lambda: None)
        assert len(factory.streams) == 1 and not factory.streams[0].aborted
        time.sleep(0.4)
        assert factory.streams[0].aborted and factory.streams[0].closed
        assert player.play(cosine(16000, 0.05), 16000, lambda: None)
        assert len(factory.streams) == 2
    finally:
        player.close()


def test_close_ends_everything(rig: Any) -> None:
    thread, result, started = play_in_thread(rig.player, cosine(22050, 3.0), 22050)
    assert started.wait(2)
    rig.player.close()
    thread.join(2)
    assert result["ok"] is False
    assert rig.factory.streams[0].aborted
    assert rig.player.play(cosine(16000, 0.05), 16000, lambda: None) is False


# --- the resampler -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("src", "dst"), [(22050, 48000), (16000, 48000), (22050, 16000), (48000, 44100), (22050, 44100)])
def test_resample_keeps_a_tone(src: int, dst: int) -> None:
    x = cosine(src, 0.5, 1000.0, 0.8)
    y = resample(x, src, dst)
    assert y.size == -(-x.size * dst // src)
    expected = cosine(dst, y.size / dst + 1, 1000.0, 0.8)[: y.size]
    assert np.abs(y - expected)[300:-300].max() < 1e-3


def test_resample_rejects_what_the_target_rate_cannot_carry() -> None:
    y = resample(cosine(22050, 0.5, 9000.0, 1.0), 22050, 16000)  # above 8 kHz
    assert 20 * np.log10(np.sqrt(np.mean(y[300:-300] ** 2)) / np.sqrt(0.5)) < -70


def test_resample_same_rate_is_a_copy() -> None:
    x = cosine(16000, 0.1)
    y = resample(x, 16000, 16000)
    assert np.array_equal(x, y) and y is not x


# --- live ----------------------------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("TAMAKAMO_LIVE_AUDIO") != "1", reason="plays sound; set TAMAKAMO_LIVE_AUDIO=1")
def test_live_plays_and_stops_on_the_default_output_device() -> None:
    from tamakamo.platform.audiohost import PortAudioHost

    host = PortAudioHost()
    player = Player(host, lambda: "auto", linger_s=1.0)
    host.subscribe(player)
    listener = Listener()
    player.subscribe(listener)
    try:
        status = player.device()
        assert status.name and status.follows_default and not status.missing
        starts: list[float] = []
        t0 = time.monotonic()
        assert player.play(cosine(22050, 0.4, 660.0, 0.1), 22050, lambda: starts.append(time.monotonic())) is True
        assert starts and starts[0] - t0 < 0.5
        thread, result, started = play_in_thread(player, cosine(22050, 3.0, 440.0, 0.1), 22050)
        assert started.wait(2)
        time.sleep(0.2)
        t1 = time.monotonic()
        player.stop()
        thread.join(2)
        assert result["ok"] is False and result["at"] - t1 < 0.1
        assert len(listener.playbacks()) == 2
    finally:
        player.close()
