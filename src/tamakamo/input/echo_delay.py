# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""How late the echo of this computer is, measured from what the app plays (architecture 6.13).

The raw microphone is cross-correlated with the played sound over the first seconds of a playback. An
estimate counts with a clear peak; three that agree move the reference for this microphone and output:
it is placed ``offset`` after the start mark, or, when the echo comes sooner than the reference could
follow, ``pad`` of silence is played before the sound. Kept in ``echo.json``; no audio is stored.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tamakamo.contracts.input import SAMPLE_RATE
from tamakamo.core.files import atomic_write_text

log = logging.getLogger(__name__)

HEAD_S = 2.0  # how much of a playback is compared
SEARCH_S = 1.0  # the longest delay looked for (Bluetooth speakers need hundreds of ms)
MIN_PEAK_RATIO = 20.0  # peak of the correlation over its median
AGREE, AGREE_MS = 3, 15.0
LEAD_MIN_MS, LEAD_MAX_MS, LEAD_MS = 20.0, 120.0, 60.0
"""The echo should come this long after the reference: the 200 ms filter covers 20 to 120 ms well."""


def estimate_delay(reference: np.ndarray, mic: np.ndarray) -> tuple[float, float] | None:
    """``(delay in ms, peak ratio)`` of ``mic`` behind ``reference``; None without a clear peak."""
    if reference.size < SAMPLE_RATE // 2 or float(np.sqrt(np.mean(np.square(reference)))) < 1e-3:
        return None
    # The first difference flattens the spectrum of speech: the peak gets sharp.
    ref = np.diff(reference.astype(np.float64), prepend=reference[:1])
    heard = np.diff(mic.astype(np.float64), prepend=mic[:1])
    size = 1 << int(np.ceil(np.log2(ref.size + heard.size)))
    correlation = np.fft.irfft(np.fft.rfft(heard, size) * np.conj(np.fft.rfft(ref, size)), size)
    magnitude = np.abs(correlation[: int(SEARCH_S * SAMPLE_RATE)])
    median = float(np.median(magnitude))
    if median <= 0.0:
        return None
    peak = int(np.argmax(magnitude))
    ratio = float(magnitude[peak]) / median
    return (peak * 1000.0 / SAMPLE_RATE, ratio) if ratio >= MIN_PEAK_RATIO else None


def place(delay_ms: float, offset_ms: float, pad_ms: float) -> tuple[float, float]:
    """``delay_ms``: the echo after the start mark with the present pad. Returns ``(offset, pad)``."""
    if LEAD_MIN_MS <= delay_ms - offset_ms <= LEAD_MAX_MS:
        return offset_ms, pad_ms
    own = delay_ms - pad_ms  # what the devices themselves add
    return (own - LEAD_MS, 0.0) if own >= LEAD_MS else (0.0, LEAD_MS - own)


@dataclass(frozen=True, slots=True)
class Placement:
    offset_ms: float = 0.0
    pad_ms: float = 0.0
    delay_ms: float | None = None
    """The measured delay of the echo without the pad; None until measured."""


class EchoPlacements:
    """Placement per microphone and output device; thread-safe."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._pairs: dict[tuple[str, str], Placement] = {}
        self._estimates: dict[tuple[str, str], list[float]] = {}
        self._load()

    def get(self, microphone: str, output: str) -> Placement:
        with self._lock:
            return self._pairs.get((microphone, output), Placement())

    def add(self, microphone: str, output: str, delay_ms: float, pad_ms: float) -> None:
        """One playback's estimate, measured while ``pad_ms`` of silence led the sound."""
        key = (microphone, output)
        with self._lock:
            estimates = (self._estimates.get(key, []) + [delay_ms - pad_ms])[-AGREE:]
            self._estimates[key] = estimates
            if len(estimates) < AGREE:
                return
            own = float(np.median(estimates))
            if any(abs(e - own) > AGREE_MS for e in estimates):
                return
            before = self._pairs.get(key, Placement())
            offset, pad = place(own + before.pad_ms, before.offset_ms, before.pad_ms)
            after = Placement(round(offset, 1), round(pad, 1), round(own, 1))
            if after.pad_ms != before.pad_ms:
                self._estimates[key] = []  # measured with the old pad
            if after == before:
                return
            self._pairs[key] = after
            if (after.offset_ms, after.pad_ms) != (before.offset_ms, before.pad_ms):
                log.info("echo delay %.0f ms: reference offset %.0f ms, pad %.0f ms", own, after.offset_ms, after.pad_ms)
            self._save()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            for item in json.loads(self._path.read_text(encoding="utf-8"))["pairs"]:
                delay = item.get("delay_ms")
                self._pairs[(str(item["microphone"]), str(item["output"]))] = Placement(
                    max(0.0, float(item["offset_ms"])), max(0.0, float(item["pad_ms"])),
                    None if delay is None else float(delay))  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("echo.json unreadable; the echo delay is measured again")
            self._pairs = {}

    def _save(self) -> None:
        if self._path is None:
            return
        pairs = [{"microphone": m, "output": o, "offset_ms": p.offset_ms, "pad_ms": p.pad_ms, "delay_ms": p.delay_ms}
                 for (m, o), p in self._pairs.items()]  # fmt: skip
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self._path, json.dumps({"version": 1, "pairs": pairs}, indent=2) + "\n")
        except OSError as exc:
            log.warning("echo.json not written (%s)", type(exc).__name__)
