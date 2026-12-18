# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``EchoStage`` (D11, section 6.13, RUN-11): the audio source plus echo cancellation as ``PipelineAudio``.

It receives a copy of all app sound through ``PlaybackReference`` (it is the ``PlaybackListener``) and
places each playback on the microphone sample axis: at ``AudioSource.now()`` when the device takes the
first block, plus the stored offset of this microphone/output pair. It feeds microphone and reference
frame by frame to the ``echo_canceller`` provider and hands the pipeline ``detect``, ``speech`` and the
raw microphone at the same positions; ``lag`` is the canceller's delay.

Without a canceller (setting ``none``, a device without an echo, or the speexdsp library missing or
failing) ``detect`` and ``speech`` are the raw microphone and ``lag`` is 0: a canceller failure never
stops listening. While the canceller runs, the delay of the echo is measured from each long enough
playback (``echo_delay``) and the reference is placed for the microphone and output in use.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from tamakamo.contracts.common import Clock
from tamakamo.contracts.input import SAMPLE_RATE, AudioFrame, AudioSource, EchoCanceller
from tamakamo.input.echo_delay import HEAD_S, SEARCH_S, EchoPlacements, estimate_delay

log = logging.getLogger(__name__)

REFERENCE_SECONDS = 20
NO_ECHO_FORMS = frozenset({"headphones", "headset"})


def echo_by_default(form: str) -> bool:
    """Whether a playback device of this form needs echo cancellation when the user has not chosen."""
    return form not in NO_ECHO_FORMS


def echo_wanted(setting: str, choice: str | None, form: str) -> bool:
    """RUN-11, per output device: the global switch first, then the user's choice for this device
    (``on`` or ``off``), else its form."""
    if setting != "speex":
        return False
    return choice == "on" if choice in ("on", "off") else echo_by_default(form)


def _in_background(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="echo-delay", daemon=True).start()


@dataclass
class _Measurement:
    """One playback being compared with the microphone from its start mark."""

    pair: tuple[str, str]
    mark: int
    pad_ms: float
    head: list[np.ndarray] = field(default_factory=list)
    size: int = 0


class _Reference:
    """Samples addressed by microphone position; zeros where nothing was written."""

    def __init__(self, capacity: int) -> None:
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity

    def write(self, position: int, samples: np.ndarray) -> None:
        n = min(samples.size, self._capacity)
        if n == 0:
            return
        idx = (np.arange(position, position + n)) % self._capacity
        self._buf[idx] = samples[:n]

    def clear(self, begin: int, end: int) -> None:
        if end > begin:
            self._buf[np.arange(begin, min(end, begin + self._capacity)) % self._capacity] = 0.0

    def read(self, begin: int, end: int) -> np.ndarray:
        idx = np.arange(begin, end) % self._capacity
        out = self._buf[idx].copy()
        self._buf[idx] = 0.0  # consumed: a position is read once
        return out

    def peek(self, begin: int, end: int) -> np.ndarray:
        return self._buf[np.arange(begin, end) % self._capacity].copy()


class EchoStage:
    """Contracts ``PipelineAudio`` and ``PlaybackListener``."""

    def __init__(self, source: AudioSource, clock: Clock, canceller: EchoCanceller | None = None,
                 offset: int = 0, placements: EchoPlacements | None = None,
                 background: Callable[[Callable[[], None]], None] = _in_background) -> None:  # fmt: skip
        self._source = source
        self._clock = clock
        self._canceller = canceller
        self._offset = offset
        self._placements = placements
        self._background = background
        self._heard = _Reference(REFERENCE_SECONDS * SAMPLE_RATE)  # the raw microphone, for the delay
        self._measurements: dict[str, _Measurement] = {}
        self._lock = threading.Lock()
        self._reference = _Reference(REFERENCE_SECONDS * SAMPLE_RATE)
        self._playbacks: dict[str, list[int]] = {}  # playback id -> [start position, next position]
        self._position = 0
        self._pending = np.zeros(0, dtype=np.float32)
        self._swap: tuple[EchoCanceller | None] | None = None
        self.failed = False

    @property
    def lag(self) -> int:
        return 0 if self._canceller is None or self.failed else int(self._canceller.lag)

    @property
    def running(self) -> bool:
        return self._canceller is not None and not self.failed

    @property
    def selected(self) -> bool:
        """A canceller is in place or about to be: the switch waits for the audio thread's next read,
        which does not come while the microphone is closed."""
        with self._lock:
            swap = self._swap
        return swap[0] is not None if swap is not None else self.running

    # --- PipelineAudio ------------------------------------------------------------------------------

    def set_canceller(self, canceller: EchoCanceller | None) -> None:
        """The Audio page's switch (D11): taken at the next read, on the audio thread."""
        with self._lock:
            self._swap = (canceller,)

    @property
    def has_canceller(self) -> bool:
        return self._canceller is not None

    def read(self, timeout: float) -> AudioFrame | None:
        with self._lock:
            swap, self._swap = self._swap, None
        if swap is not None:
            self._canceller = swap[0]
            self.failed = False
            if self._canceller is not None:
                self._canceller.reset()
        block = self._source.read(timeout)
        if block is None:
            return None
        raw = np.asarray(block.samples, dtype=np.float32)
        position = self._position
        self._position += raw.size
        if self._placements is not None:
            self._heard.write(position, raw)
            self._measure(self._position)
        if not self.running:
            if self._pending.size:  # the canceller just failed: release what it held
                raw = np.concatenate((self._pending, raw))
                position -= self._pending.size
                self._pending = np.zeros(0, dtype=np.float32)
            return AudioFrame(position, raw, raw, raw)
        # Only whole canceller frames are processed; the remainder waits for the next block, so the
        # frame delivered starts where the previous one ended and all signals share positions.
        mic = np.concatenate((self._pending, raw)) if self._pending.size else raw
        start = position - self._pending.size
        whole = mic.size - mic.size % int(self._canceller.frame)  # type: ignore[union-attr]
        self._pending = mic[whole:].copy()
        if whole == 0:
            return AudioFrame(start, mic[:0], mic[:0], mic[:0])
        with self._lock:
            ref = self._reference.read(start, start + whole)
        try:
            detect, speech = self._process(mic[:whole], ref)
        except Exception:  # noqa: BLE001 - the canceller failing never stops listening (D11)
            log.exception("echo canceller failed; listening continues without it")
            self.failed = True
            return AudioFrame(start, mic[:whole], mic[:whole], mic[:whole])
        return AudioFrame(start, detect, speech, mic[:whole])

    def position_at(self, t: float) -> int:
        """Microphone position at session time ``t``."""
        return self._source.now() - int((self._clock.now() - t) * SAMPLE_RATE)

    def reset(self) -> None:
        """A device switch, a reopen or lost blocks (sections 6.11, 6.13)."""
        with self._lock:
            self._playbacks.clear()
            self._measurements.clear()
        if self._canceller is not None and not self.failed:
            self._canceller.reset()

    def _process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self._canceller is not None
        frame = int(self._canceller.frame)
        detect_parts, speech_parts = [], []
        for i in range(0, mic.size, frame):
            d, s = self._canceller.process(mic[i : i + frame], ref[i : i + frame])
            detect_parts.append(d)
            speech_parts.append(s)
        return np.concatenate(detect_parts), np.concatenate(speech_parts)

    # --- PlaybackListener ---------------------------------------------------------------------------

    def started(self, playback_id: str, device: str, device_time: float | None = None) -> int:
        offset, pad_ms = self._offset, 0.0
        microphone = str(getattr(self._source, "device", ""))
        measure = self._placements is not None and self.running
        if measure and self._placements is not None:
            stored = self._placements.get(microphone, device)
            if stored.delay_ms is not None:
                offset, pad_ms = round(stored.offset_ms * SAMPLE_RATE / 1000), stored.pad_ms
        with self._lock:
            mark = self._source.now()
            self._playbacks[playback_id] = [mark + offset, mark + offset]
            if measure:
                self._measurements[playback_id] = _Measurement((microphone, device), mark, pad_ms)
        return round(pad_ms * SAMPLE_RATE / 1000)

    def chunk(self, playback_id: str, samples: np.ndarray) -> None:
        with self._lock:
            placement = self._playbacks.get(playback_id)
            if placement is None:
                return
            self._reference.write(placement[1], np.asarray(samples, dtype=np.float32))
            placement[1] += samples.size
            measurement = self._measurements.get(playback_id)
            if measurement is not None and measurement.size < int(HEAD_S * SAMPLE_RATE):
                measurement.head.append(np.array(samples, dtype=np.float32))
                measurement.size += samples.size

    def stopped(self, playback_id: str, played: int) -> None:
        with self._lock:
            placement = self._playbacks.pop(playback_id, None)
            if placement is None:
                return
            start, written = placement
            self._reference.clear(start + played, written)  # the reference ends where the sound did
            if played < int(HEAD_S * SAMPLE_RATE):
                self._measurements.pop(playback_id, None)  # too short to measure

    def _measure(self, heard_to: int) -> None:
        """Audio thread: hand on every playback whose echo must have been heard by now."""
        head_size, tail = int(HEAD_S * SAMPLE_RATE), int((HEAD_S + SEARCH_S) * SAMPLE_RATE)
        with self._lock:
            ready = [key for key, m in self._measurements.items() if m.size >= head_size and heard_to >= m.mark + tail]
            due = [self._measurements.pop(key) for key in ready]
        for measurement in due:
            reference = np.concatenate(measurement.head)[:head_size]
            heard = self._heard.peek(measurement.mark, measurement.mark + tail)
            self._background(lambda m=measurement, r=reference, h=heard: self._estimate(m, r, h))

    def _estimate(self, measurement: _Measurement, reference: np.ndarray, heard: np.ndarray) -> None:
        found = estimate_delay(reference, heard)
        if found is None:
            log.debug("echo delay: no clear echo in this playback")
        elif self._placements is not None:
            self._placements.add(*measurement.pair, found[0], measurement.pad_ms)
