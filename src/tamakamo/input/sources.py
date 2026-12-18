# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio sources (provider kind ``audio_source``): the raw microphone ``wasapi`` and ``file`` for tests.

``wasapi`` (D10, section 6.11, RUN-6, RUN-9):

- Shared mode only, never exclusive, 16 kHz with Windows' conversion; device ``auto`` (the Windows
  default, followed) or a full endpoint name, never PortAudio's default device (MME truncates names).
- The PortAudio callback only copies the block into a queue.
- Watchdog: no block for ``WATCHDOG_S`` outside a pause, or an inactive stream, is a break; a newly
  opened stream gets ``FIRST_BLOCK_S`` for its first block: a Bluetooth headset microphone first
  switches the headset to its call profile, and the 0.6 s limit closed it before any audio came, over
  and over (Bose earbuds chosen while Teams used another microphone, 2026-12-11). The class
  of a break comes from state: the device is not listed -> ``lost``; it is listed but cannot be opened
  -> ``busy`` (another app holds it exclusively: no sound, no response); blocks arrive but stay digital
  silence for ``NO_SIGNAL_S`` -> ``no_signal`` (permission revoked, muted).
- Reopen after 0.25, 0.5, 1 and 2 s, then every 2 s; the delays start over only after a stream has
  delivered audio, so a device that opens but stays silent backs off. The state turns ``ok`` with the
  first block, not at the opening. Every reopen and every lost block grow ``breaks``.
"""

import logging
import queue
import threading
import time
import wave
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from tamakamo.contracts.common import DeviceStatus
from tamakamo.contracts.input import SAMPLE_RATE, AudioBlock
from tamakamo.contracts.platform import AudioHost

log = logging.getLogger(__name__)

BLOCK = 512  # 32 ms: the pipeline's evidence rules assume 32 ms blocks (section 6.5)
QUEUE_SECONDS = 10
WATCHDOG_S = 0.6
FIRST_BLOCK_S = 5.0
NO_SIGNAL_S = 3.0
SILENCE_PEAK = 1e-5
REOPEN_DELAYS = (0.25, 0.5, 1.0, 2.0)


def _sd():  # type: ignore[no-untyped-def]
    import sounddevice

    return sounddevice


class WasapiSource:
    """Contract ``AudioSource`` and ``AudioStreamHolder``. ``on_state(mic)`` reports ok/lost/busy/no_signal."""

    def __init__(
        self,
        host: AudioHost,
        device_setting: Callable[[], Any],
        on_state: Callable[[str], None] = lambda state: None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._host = host
        self._setting = device_setting
        self._on_state = on_state
        self._stream_factory = stream_factory
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_SECONDS * SAMPLE_RATE // BLOCK)
        self._lock = threading.RLock()
        """The stream and its state. Taken after ``host.lock`` (contract ``AudioHost``), never by the
        stream callback: closing a stream waits for its callback to return."""
        self._counts = threading.Lock()
        """The callback's counters only; never held while PortAudio is called."""
        self._stream: Any = None
        self._captured = 0  # samples handed out by read()
        self._received = 0  # samples received by the callback
        self._last_block = time.monotonic()
        self._got_block = False  # the open stream has delivered audio
        self._silent_since: float | None = None
        self._wanted_open = False
        self._reopen_attempt = 0
        self._next_reopen = 0.0
        self.device = ""
        self.follows_default = True
        self.breaks = 0
        self.state = "lost"
        host.subscribe(self)

    # --- contract AudioSource -----------------------------------------------------------------------

    def read(self, timeout: float) -> AudioBlock | None:
        try:
            samples = self._queue.get(timeout=timeout)
        except queue.Empty:
            self._watchdog()
            return None
        self._captured += samples.size
        return AudioBlock(samples)

    def now(self) -> int:
        with self._counts:
            since = time.monotonic() - self._last_block
            # Counted like the blocks read: one thrown away (close, full queue) must not move the clock,
            # or the echo reference slides away from the microphone samples.
            waiting = self._captured + self._queue.qsize() * BLOCK
            return waiting + int(min(since, BLOCK / SAMPLE_RATE) * SAMPLE_RATE)

    # --- control ------------------------------------------------------------------------------------

    def open(self) -> None:
        with self._host.lock, self._lock:
            self._wanted_open = True
            self._reopen_attempt = 0
            self._try_open()

    def close(self) -> None:
        with self._host.lock, self._lock:
            self._wanted_open = False
            self._close_stream()
            self.device = ""  # nothing in use: a paused app shows no stale device (2026-12-11)
            while not self._queue.empty():
                self._queue.get_nowait()

    def status(self) -> DeviceStatus:
        return DeviceStatus(self.device, self.follows_default)

    # --- AudioStreamHolder (AudioHost re-initialisation) --------------------------------------------

    def close_streams(self) -> None:
        with self._host.lock, self._lock:
            self._close_stream()

    def reopen_streams(self) -> None:
        with self._host.lock, self._lock:
            if self._wanted_open:
                self._reopen_attempt = 0
                self._try_open()

    # --- internals ----------------------------------------------------------------------------------

    def _wanted_name(self) -> str | None:
        value = self._setting()
        if isinstance(value, Mapping):
            return str(value.get("name") or "") or None
        return None

    def _try_open(self) -> bool:
        name = self._wanted_name()
        self.follows_default = name is None
        found = self._host.device_index("input", name)
        if found is None:
            self._set_state("lost")
            self._schedule_reopen()
            return False
        index, full_name, _ = found
        try:
            factory = self._stream_factory or self._make_stream
            stream = factory(index)
            stream.start()
        except Exception as exc:  # noqa: BLE001 - classified, never raised to the caller
            log.info("microphone did not open (%s); it is listed, so another app may hold it", type(exc).__name__)
            self._set_state("busy")
            self._schedule_reopen()
            return False
        self._stream = stream
        self.device = full_name
        self.breaks += 1
        with self._counts:
            self._last_block = time.monotonic()
            self._got_block = False
        self._silent_since = None
        return True  # "ok" comes with the first block (_callback)

    def _make_stream(self, index: int) -> Any:
        sd = _sd()
        return sd.InputStream(
            device=index,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK,
            callback=self._callback,
            extra_settings=sd.WasapiSettings(exclusive=False, auto_convert=True),
        )

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        block = np.array(indata[:, 0], dtype=np.float32, copy=True)
        with self._counts:  # not self._lock: abort() waits for this callback while holding that lock
            self._received += block.size
            self._last_block = time.monotonic()
            first, self._got_block = not self._got_block, True
            if getattr(status, "input_overflow", False):
                self.breaks += 1
        if first and self.state != "ok":
            self._set_state("ok")
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            self.breaks += 1
        if float(np.max(np.abs(block))) <= SILENCE_PEAK:
            if self._silent_since is None:
                self._silent_since = time.monotonic()
        else:
            self._silent_since = None
            if self.state == "no_signal":
                self._set_state("ok")

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:  # noqa: BLE001 - a broken stream is gone anyway
                pass

    def _schedule_reopen(self) -> None:
        delay = REOPEN_DELAYS[min(self._reopen_attempt, len(REOPEN_DELAYS) - 1)]
        self._reopen_attempt += 1
        self._next_reopen = time.monotonic() + delay

    def _watchdog(self) -> None:
        """Called when no block arrived within a read timeout."""
        with self._host.lock, self._lock:  # the host's lock first: it may reopen or look up the device
            if not self._wanted_open:
                return
            now = time.monotonic()
            if self._stream is None:
                if now >= self._next_reopen:
                    self._try_open()
                return
            active = bool(getattr(self._stream, "active", True))
            delivered = self._got_block
            if not active or now - self._last_block > (WATCHDOG_S if delivered else FIRST_BLOCK_S):
                log.info("microphone stream broke" if delivered else "microphone opened but sent no audio")
                self.breaks += 1
                self._close_stream()
                listed = self._host.device_index("input", self._wanted_name()) is not None
                self._set_state("busy" if listed else "lost")
                if delivered:
                    self._reopen_attempt = 0  # a working stream broke: reopen at once; a silent one backs off
                self._schedule_reopen()
                return
            if self._silent_since is not None and now - self._silent_since > NO_SIGNAL_S and self.state == "ok":
                self._set_state("no_signal")

    def check_signal(self) -> None:
        """Called by the audio core thread between blocks: ``no_signal`` detection while blocks arrive."""
        if self._silent_since is not None and time.monotonic() - self._silent_since > NO_SIGNAL_S and self.state == "ok":
            self._set_state("no_signal")

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self._on_state(state)


class FileSource:
    """Provider ``file``: replays a 16 kHz mono 16-bit WAV in 32 ms blocks, then silence (tests, V4)."""

    def __init__(self, path: Path | None = None, samples: np.ndarray | None = None, *, realtime: bool = False,
                 tail_s: float = 6.0) -> None:  # fmt: skip
        if samples is None:
            if path is None:
                raise ValueError("a path or samples")
            samples = read_wav(path)
        tail = np.zeros(int(tail_s * SAMPLE_RATE), dtype=np.float32)
        self._samples = np.concatenate((np.asarray(samples, dtype=np.float32), tail))
        self._pos = 0
        self._realtime = realtime
        self._started = time.monotonic()
        self.device = f"file:{path.name if path else 'samples'}"
        self.breaks = 0
        self.finished = threading.Event()

    def read(self, timeout: float) -> AudioBlock | None:
        if self._pos >= self._samples.size:
            self.finished.set()
            time.sleep(min(timeout, 0.01))
            return None
        if self._realtime:
            due = self._started + (self._pos + BLOCK) / SAMPLE_RATE
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        block = self._samples[self._pos : self._pos + BLOCK]
        self._pos += block.size
        return AudioBlock(block)

    def now(self) -> int:
        return self._pos

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def status(self) -> DeviceStatus:
        return DeviceStatus(self.device, False)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM")
        rate, channels = wf.getframerate(), wf.getnchannels()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        positions = np.arange(0, data.size, rate / SAMPLE_RATE)
        data = np.interp(positions, np.arange(data.size), data).astype(np.float32)
    return data
