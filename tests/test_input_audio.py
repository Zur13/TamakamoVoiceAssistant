# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""EchoStage placement, the WASAPI source's recovery classes and the data recogniser, without hardware."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tamakamo.contracts.input import SAMPLE_RATE
from tamakamo.core.clock import SessionClock
from tamakamo.input.echo import EchoStage
from tamakamo.input.providers.faster_whisper.recognizer import FasterWhisperRecognizer
from tamakamo.input.ring import RingBuffer
from tamakamo.input.sources import BLOCK, FileSource, WasapiSource


def test_ring_buffer_positions() -> None:
    ring = RingBuffer(10)
    ring.write(np.arange(7, dtype=np.float32))
    ring.write(np.arange(7, 15, dtype=np.float32))
    assert ring.start == 5 and ring.end == 15
    assert list(ring.read(3, 8)) == [5.0, 6.0, 7.0]
    ring.skip_to(20)
    assert ring.end == 20 and list(ring.read(14, 17)) == [14.0, 0.0, 0.0]


class SubtractCanceller:
    """Echo canceller test double: removes the reference exactly (perfect placement => silence)."""

    frame = 160
    lag = 0

    def __init__(self) -> None:
        self.resets = 0

    def process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = mic - ref
        return out, out

    def reset(self) -> None:
        self.resets += 1


def test_reference_is_placed_on_the_microphone_axis() -> None:
    rng = np.random.default_rng(3)
    played = (0.2 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32)
    mic = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    mic[BLOCK * 4 : BLOCK * 4 + played.size] = played  # the echo arrives at block 4
    source = FileSource(samples=mic, tail_s=0)
    canceller = SubtractCanceller()
    stage = EchoStage(source, SessionClock(), canceller)
    for _ in range(4):
        stage.read(0.1)
    assert source.now() == BLOCK * 4
    stage.started("p1", "Speakers")
    for i in range(0, played.size, 800):
        stage.chunk("p1", played[i : i + 800])
    out = [f for f in (stage.read(0.1) for _ in range(30)) if f is not None]
    residual = np.concatenate([f.detect for f in out])
    assert float(np.max(np.abs(residual))) < 1e-6
    assert all(np.array_equal(f.raw, mic[f.position : f.position + f.raw.size]) for f in out)
    assert all(f.raw.size % 160 == 0 for f in out)
    positions = [f.position for f in out]
    assert all(b == a + f.raw.size for a, b, f in zip(positions, positions[1:], out, strict=False))


def test_stopped_cuts_the_reference_and_a_failing_canceller_is_bypassed() -> None:
    mic = np.full(SAMPLE_RATE, 0.1, dtype=np.float32)
    stage = EchoStage(FileSource(samples=mic, tail_s=0), SessionClock(), SubtractCanceller())
    stage.started("p", "dev")
    stage.chunk("p", np.full(4000, 0.1, dtype=np.float32))
    stage.stopped("p", 1000)  # the device played only 1000 samples
    frames = [stage.read(0.1) for _ in range(8)]
    detect = np.concatenate([f.detect for f in frames])
    assert np.allclose(detect[:1000], 0.0) and np.allclose(detect[1000:4000], 0.1)

    class Broken(SubtractCanceller):
        def process(self, mic, ref):  # type: ignore[no-untyped-def]
            raise RuntimeError("dll crashed")

    broken = EchoStage(FileSource(samples=mic, tail_s=0), SessionClock(), Broken())
    frame = broken.read(0.1)
    assert frame is not None and broken.failed and broken.lag == 0
    assert np.array_equal(frame.detect, frame.raw)  # listening continues without it (D11)


# --- WASAPI source with a fake stream -------------------------------------------------------------


class FakeHost:
    """``AudioHost``: its lock is re-entrant, and a device lookup checks the lock order (the host's lock
    is held by the caller), as a lookup under only the holder's lock deadlocks with ``reinitialize``."""

    def __init__(self) -> None:
        self.listed = True
        self.holders: list = []
        self.lock = threading.RLock()
        self.unordered = 0

    def device_index(self, kind, name):  # type: ignore[no-untyped-def]
        if not self.lock._is_owned():  # type: ignore[attr-defined]
            self.unordered += 1
        with self.lock:
            return (3, "Microphone Array (Test)", True) if self.listed else None

    def subscribe(self, holder) -> None:  # type: ignore[no-untyped-def]
        self.holders.append(holder)

    def reinitialize(self) -> None:
        with self.lock:
            for holder in self.holders:
                holder.close_streams()
            for holder in self.holders:
                holder.reopen_streams()


class FakeStream:
    def __init__(self, callback, fail: bool = False, silent: bool = False) -> None:  # type: ignore[no-untyped-def]
        self._callback, self._fail, self._silent = callback, fail, silent
        self.active = False
        self._stop = threading.Event()

    def start(self) -> None:
        if self._fail:
            raise OSError("-9996 invalid device")
        self.active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(BLOCK / SAMPLE_RATE):
            data = np.zeros((BLOCK, 1), np.float32) if self._silent else np.full((BLOCK, 1), 0.05, np.float32)
            self._callback(data, BLOCK, None, SimpleNamespace(input_overflow=False))

    def halt(self) -> None:
        self._stop.set()

    def abort(self) -> None:
        """Like PortAudio: returns only when the callback thread has ended."""
        self._stop.set()
        self.active = False
        thread = getattr(self, "_thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(5)
            assert not thread.is_alive(), "abort() waited for a callback that never returned"

    def close(self) -> None:
        pass


def read_for(source: WasapiSource, seconds: float) -> int:
    end, n = time.monotonic() + seconds, 0
    while time.monotonic() < end:
        block = source.read(0.05)
        if block is not None:
            n += block.samples.size
    return n


def test_opens_reads_and_recovers_from_a_lost_device() -> None:
    host = FakeHost()
    streams: list[FakeStream] = []
    states: list[str] = []
    source = WasapiSource(host, lambda: "auto", states.append,  # type: ignore[arg-type]
                          stream_factory=lambda index: streams.append(FakeStream(source._callback)) or streams[-1])  # fmt: skip
    source.open()
    assert read_for(source, 0.3) > 0 and states == ["ok"] and source.device == "Microphone Array (Test)"
    host.listed = False
    streams[-1].halt()  # the device disappeared: blocks stop
    read_for(source, 1.0)
    assert states[-1] == "lost"
    host.listed = True
    read_for(source, 1.5)
    assert states[-1] == "ok" and source.breaks >= 2
    source.close()


def test_a_closed_microphone_reports_no_device_in_use() -> None:
    """While listening is paused the microphone is closed: the pages showed the last device (a
    disconnected Bluetooth headset) as in use, and the new choice looked ignored (2026-12-11)."""
    host = FakeHost()
    source = WasapiSource(host, lambda: "auto", stream_factory=lambda index: FakeStream(source._callback))  # type: ignore[arg-type]
    source.open()
    assert source.status().name == "Microphone Array (Test)"
    source.close()
    assert source.status().name == ""
    source.open()  # resuming opens the device the setting names now
    assert source.status().name == "Microphone Array (Test)"
    source.close()


def test_the_callback_never_waits_for_the_source_lock() -> None:
    """Closing a stream holds the source's lock and waits for the callback; a callback that took the
    same lock would never return (the hang after a device change, 2026-12-11)."""
    host = FakeHost()
    source = WasapiSource(host, lambda: "auto", stream_factory=lambda index: FakeStream(source._callback))  # type: ignore[arg-type]
    data = np.full((BLOCK, 1), 0.05, np.float32)
    with source._lock:
        callback = threading.Thread(target=source._callback, args=(data, BLOCK, None, SimpleNamespace(input_overflow=False)))
        callback.start()
        callback.join(2)
        assert not callback.is_alive()
    assert source.now() >= BLOCK


def test_device_changes_during_reads_and_reopens_never_deadlock() -> None:
    """The host's lock comes before the source's everywhere: the watchdog, open and close against
    ``reinitialize`` from the device watcher, many times over."""
    host = FakeHost()
    streams: list[FakeStream] = []
    source = WasapiSource(host, lambda: "auto",  # type: ignore[arg-type]
                          stream_factory=lambda index: streams.append(FakeStream(source._callback)) or streams[-1])  # fmt: skip
    source.open()
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            if streams:
                streams[-1].halt()  # blocks stop: the watchdog closes and reopens
            source.read(0.01)

    def watcher() -> None:
        for _ in range(60):
            host.reinitialize()
            time.sleep(0.002)

    threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=watcher, daemon=True)]
    for thread in threads:
        thread.start()
    threads[1].join(20)
    stop.set()
    threads[0].join(5)
    assert not any(thread.is_alive() for thread in threads), "deadlock"
    assert host.unordered == 0  # every device lookup came with the host's lock held
    source.close()


def test_exclusive_holder_gives_busy_without_raising() -> None:
    host = FakeHost()
    states: list[str] = []
    fail = {"on": True}
    source = WasapiSource(host, lambda: {"name": "Microphone Array (Test)"}, states.append,  # type: ignore[arg-type]
                          stream_factory=lambda index: FakeStream(source._callback, fail=fail["on"]))  # fmt: skip
    source.open()
    assert states == ["busy"] and not source.follows_default
    fail["on"] = False
    read_for(source, 1.0)
    assert states[-1] == "ok"
    source.close()


# --- data recogniser ------------------------------------------------------------------------------


class FakeWhisper:
    def __init__(self, path, device, compute_type, cpu_threads, local_files_only) -> None:  # type: ignore[no-untyped-def]
        self.args = (path, device, compute_type, local_files_only)
        self.supported_languages = ["en", "ru", "it"]
        self.calls: list[tuple[int, str, int]] = []

    def transcribe(self, audio, language, beam_size, vad_filter, condition_on_previous_text):  # type: ignore[no-untyped-def]
        self.calls.append((audio.size, language, beam_size))
        return iter([SimpleNamespace(text=" Buon"), SimpleNamespace(text="giorno  a tutti ")]), None


def test_data_recogniser_sets_the_language_and_warms_up() -> None:
    recognizer = FasterWhisperRecognizer(Path("C:/models/whisper"), "cuda", compute_type="int8", model_factory=FakeWhisper)
    model = recognizer._model
    assert model.args[1:] == ("cuda", "int8_float16", True)  # int8 on the GPU becomes int8_float16; offline
    assert model.calls[0][0] == SAMPLE_RATE  # one warm-up call
    transcript = recognizer.transcribe(np.zeros(8000, np.float32), "it")
    assert transcript.text == "Buongiorno a tutti" and transcript.language == "it"
    assert recognizer.languages == frozenset({"en", "ru", "it"})
    cpu = FasterWhisperRecognizer(Path("m"), "cpu", model_factory=FakeWhisper)
    assert cpu._model.args[2] == "int8" and cpu._model.calls[-1][2] == 1


class LateStream(FakeStream):
    """Delivers its first block only after ``delay`` (a Bluetooth headset microphone), or never."""

    def __init__(self, callback, delay: float | None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(callback)
        self._delay = delay

    def _run(self) -> None:
        if self._delay is None or self._stop.wait(self._delay):
            return
        super()._run()


def test_a_slow_first_block_is_waited_for() -> None:
    """2026-12-11: during a Teams call the headset microphone needed more than 0.6 s for its first
    block, and the watchdog reopened it every 1.6 s for as long as the call lasted."""
    host = FakeHost()
    opened: list[LateStream] = []
    states: list[str] = []
    source = WasapiSource(host, lambda: "auto", states.append,  # type: ignore[arg-type]
                          stream_factory=lambda index: opened.append(LateStream(source._callback, 1.2)) or opened[-1])  # fmt: skip
    source.open()
    assert states == []  # not "ok" before audio arrives
    assert read_for(source, 2.0) > 0
    assert len(opened) == 1 and states == ["ok"]  # waited, not reopened
    source.close()


def test_a_microphone_that_stays_silent_backs_off(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from tamakamo.input import sources

    monkeypatch.setattr(sources, "FIRST_BLOCK_S", 0.2, raising=False)
    host = FakeHost()
    opens: list[float] = []
    states: list[str] = []

    def factory(index: int) -> LateStream:
        opens.append(time.monotonic())
        return LateStream(source._callback, None)

    source = WasapiSource(host, lambda: "auto", states.append, stream_factory=factory)  # type: ignore[arg-type]
    source.open()
    read_for(source, 3.0)
    gaps = [b - a for a, b in zip(opens, opens[1:], strict=False)]
    assert len(opens) >= 4 and gaps[2] > gaps[0] + 0.4  # 0.25, 0.5, 1 s after each silent try
    assert "ok" not in states and states[0] == "busy"  # listed but silent: never shown as working
    source.close()


def test_blocks_thrown_away_do_not_move_the_sample_clock() -> None:
    """``now()`` places the echo reference: it must count what ``read`` delivers, also after a pause."""
    host = FakeHost()
    source = WasapiSource(host, lambda: "auto", stream_factory=lambda index: FakeStream(source._callback))  # type: ignore[arg-type]
    source.open()
    delivered = read_for(source, 0.3)
    time.sleep(0.2)  # blocks pile up unread
    source.close()  # and are thrown away
    assert delivered <= source.now() <= delivered + 2 * BLOCK
