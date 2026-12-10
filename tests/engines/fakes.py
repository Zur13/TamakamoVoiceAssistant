# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fake engines (test providers, ARC-6): the contract suites run on them always, without models.

Signals stand in for speech: the fake VAD hears any sound above a level; the fake wake detector hears a
steady tone at ``WAKE_HZ``; the fake command recogniser hears a phrase as a tone whose pitch is derived
from the phrase (``FakeCommandRecognizer.tone_for``).
"""

import threading
import zlib

import numpy as np

from tamakamo.contracts.input import SAMPLE_RATE, CommandResult, Detection
from tamakamo.input.phrases import normalize

HOP = 256
BIN = SAMPLE_RATE / HOP  # 62.5 Hz
WAKE_HZ = 1000.0


def _dominant(samples: np.ndarray) -> tuple[float, float]:
    """(peak frequency, RMS) of a hop."""
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-4:
        return 0.0, rms
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    return float(np.argmax(spectrum) * SAMPLE_RATE / samples.size), rms


class _Hops:
    """Cuts frames of any size into hops of ``HOP`` samples."""

    def __init__(self) -> None:
        self.rest = np.zeros(0, dtype=np.float32)

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        data = np.concatenate((self.rest, np.asarray(frame, dtype=np.float32).reshape(-1)))
        whole = data.size - data.size % HOP
        self.rest = data[whole:]
        hops = [data[i : i + HOP] for i in range(0, whole, HOP)]
        return hops


class FakeVad:
    """Speech = level above ``level``; 1.0 or 0.0 like ``silero``."""

    def __init__(self, level: float = 0.01) -> None:
        self.level = level

    def speech_prob(self, frame: np.ndarray) -> float:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return 0.0
        return 1.0 if float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) >= self.level else 0.0

    def reset(self) -> None:
        pass


class FakeWakeDetector:
    """Triggers once per steady tone of ``WAKE_HZ`` lasting ``min_s``; ``phrase_end`` unknown."""

    def __init__(self, name: str = "fake_wake", min_s: float = 0.3) -> None:
        self.name = name
        self._need = int(min_s * SAMPLE_RATE)
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self._hops = _Hops()
        self._run = 0
        self._fired = False

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        with self._lock:
            consumed = self._hops.rest.size
            found = None
            for i, hop in enumerate(self._hops.push(frame)):
                freq, rms = _dominant(hop)
                if rms > 0.01 and abs(freq - WAKE_HZ) < BIN / 2:
                    self._run += HOP
                else:
                    self._run, self._fired = 0, False
                if self._run >= self._need and not self._fired:
                    self._fired = True
                    end = position - consumed + (i + 1) * HOP
                    found = found or Detection(self.name, end, 1.0)
            return found


class FakeCommandRecognizer:
    """A tone per phrase; a decision at the first silence after at least ``min_s`` of one phrase's tone.

    ``vocabulary``: the words it knows (``unknown_words``). Trap words are accepted and ignored.
    """

    MIN_S = 0.2
    END_SILENCE_S = 0.3

    def __init__(self, vocabulary: set[str]) -> None:
        self.vocabulary = {normalize(w) for w in vocabulary}
        self._phrases: dict[str, str] = {}
        self._lock = threading.Lock()
        self.start(0)

    @staticmethod
    def tone_for(phrase: str) -> float:
        return 375.0 + (zlib.crc32(normalize(phrase).encode("utf-8")) % 97) * BIN  # FFT bin centres, below 6.5 kHz

    def set_phrases(self, phrases: list[str], trap_words: list[str]) -> None:
        with self._lock:
            self._phrases = {}
            for phrase in phrases:
                words = normalize(phrase).split()
                if words and all(w in self.vocabulary for w in words):
                    self._phrases.setdefault(normalize(phrase), phrase)
        self.start(self._start)

    def unknown_words(self, words: list[str]) -> list[str]:
        out: dict[str, None] = {}
        for word in words:
            for part in normalize(word).split():
                if part not in self.vocabulary:
                    out[part] = None
        return list(out)

    def start(self, position: int) -> None:
        with self._lock:
            self._start = position
            self._hops = _Hops()
            self._fed = 0
            self._open = True
            self._decided: CommandResult | None = None
            self._current: str | None = None
            self._run = 0
            self._quiet = 0
            self._tone_end = 0
            self._heard: list[str] = []

    def _phrase_at(self, freq: float) -> str | None:
        for key, phrase in self._phrases.items():
            if abs(self.tone_for(key) - freq) < BIN / 2:
                return phrase
        return None

    def feed(self, frame: np.ndarray) -> CommandResult | None:
        with self._lock:
            if not self._open or self._decided is not None:
                return None
            for hop in self._hops.push(frame):
                self._fed += HOP
                freq, rms = _dominant(hop)
                if rms > 0.01:
                    phrase = self._phrase_at(freq)
                    word = phrase if phrase is not None else "[unk]"
                    if word != self._current:
                        if self._current is not None:
                            self._heard.append(self._current)
                        self._current, self._run = word, 0
                    self._run += HOP
                    self._quiet = 0
                    self._tone_end = self._start + self._fed
                    continue
                self._quiet += HOP
                if self._current is not None and self._quiet >= self.END_SILENCE_S * SAMPLE_RATE:
                    result = self._close_word()
                    if result is not None:
                        self._decided = result
                        return result
            return None

    def _close_word(self) -> CommandResult | None:
        word, run = self._current, self._run
        self._current, self._run = None, 0
        if word is None:
            return None
        self._heard.append(word)
        if word != "[unk]" and run >= self.MIN_S * SAMPLE_RATE:
            return CommandResult(word, " ".join(self._heard), 1.0, self._tone_end)
        return None

    def partial(self) -> str:
        with self._lock:
            return " ".join([*self._heard, *([self._current] if self._current else [])])

    def finish(self) -> CommandResult | None:
        with self._lock:
            if not self._open:
                return None
            self._open = False
            if self._decided is not None:
                return self._decided
            result = self._close_word()
            if result is not None:
                self._decided = result
                return result
            return CommandResult(None, " ".join(self._heard), 0.0)
