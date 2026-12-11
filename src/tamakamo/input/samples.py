# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wake phrase samples (FRS-7, SEC-2, SEC-7): judging a recorded take and the samples folder.

A take is the raw microphone from just before Record until speech ends (the pipeline records it). It is
trimmed by loudness against its own background, not by the VAD's end of speech, which lags more the
noisier the room; both ends keep 0.35 s of background, because DTW pins both ends of a sample and a
sample cut tight or with a long tail misses far more often (prototype). A sample needs 0.5-3 s of
speech that is neither too quiet nor clipped. Samples are 16 kHz mono 16-bit WAV files, the only audio
the app keeps; they never leave the computer and one button deletes them all.
"""

import datetime as dt
import logging
import math
import re
import threading
import wave
from pathlib import Path

import numpy as np

from tamakamo.contracts.input import SAMPLE_RATE, WakeSample

log = logging.getLogger(__name__)

MARGIN_S = 0.35
MIN_VOICED_S, MAX_VOICED_S = 0.5, 3.0
QUIET_DB = -42.0
"""Speech quieter than this (RMS of the voiced part, dBFS) is too quiet to match reliably."""
CLIP = 0.985
"""A peak at or above this is clipped: too loud."""
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def trim(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """(the take cut to its speech plus margins, seconds of speech); empty when nothing stands out."""
    frame = SAMPLE_RATE // 100
    frames = audio[: audio.size // frame * frame].reshape(-1, frame)
    if frames.shape[0] < 5:
        return audio[:0], 0.0
    level = np.sqrt(np.convolve(np.mean(frames.astype(np.float64) ** 2, axis=1), np.ones(5) / 5, mode="same"))
    # 1.5 x background: at 3 x quiet syllables were cut off in noise and the take was refused as short
    threshold = max(1.5 * float(np.percentile(level, 20)), 0.08 * float(level.max()), 0.003)
    clusters: list[list[int]] = []  # loud stretches; gaps up to 0.3 s stay inside the phrase
    for index in np.flatnonzero(level > threshold):
        if clusters and index - clusters[-1][1] <= 30:
            clusters[-1][1] = int(index)
        else:
            clusters.append([int(index), int(index)])
    clusters = [c for c in clusters if c[1] - c[0] >= 10] or clusters  # under 0.1 s: clicks (a mouse)
    if not clusters:
        return audio[:0], 0.0
    first, last = clusters[0][0] * frame, (clusters[-1][1] + 1) * frame
    margin = int(MARGIN_S * SAMPLE_RATE)
    return audio[max(0, first - margin) : last + margin], (last - first) / SAMPLE_RATE


def judge(audio: np.ndarray) -> tuple[np.ndarray, float, float | None, str | None]:
    """(trimmed sample, seconds of speech, speech level dBFS, refusal code or None).

    Codes: ``no_speech``, ``too_short``, ``too_long``, ``too_quiet``, ``too_loud``.
    """
    sample, voiced = trim(audio)
    if sample.size == 0 or voiced <= 0:
        return sample, 0.0, None, "no_speech"
    margin = int(MARGIN_S * SAMPLE_RATE)
    core = sample[margin : max(margin + 1, sample.size - margin)]
    rms = float(np.sqrt(np.mean(np.square(core, dtype=np.float64)))) if core.size else 0.0
    level = 20 * math.log10(max(rms, 1e-6))
    if float(np.max(np.abs(sample))) >= CLIP:
        return sample, voiced, level, "too_loud"
    if voiced < MIN_VOICED_S:
        return sample, voiced, level, "too_short"
    if voiced > MAX_VOICED_S:
        return sample, voiced, level, "too_long"
    if level < QUIET_DB:
        return sample, voiced, level, "too_quiet"
    return sample, voiced, level, None


def judge_level(audio: np.ndarray) -> tuple[float, float | None, float | None, str | None]:
    """The microphone check (FRS-3): (seconds of speech, speech level dBFS, peak dBFS, refusal or None).

    Codes: ``no_speech``, ``too_quiet``, ``too_loud``; the same limits as a wake sample, without its
    length rules.
    """
    sample, voiced = trim(audio)
    if sample.size == 0 or voiced <= 0:
        return 0.0, None, None, "no_speech"
    margin = int(MARGIN_S * SAMPLE_RATE)
    core = sample[margin : max(margin + 1, sample.size - margin)]
    rms = float(np.sqrt(np.mean(np.square(core, dtype=np.float64)))) if core.size else 0.0
    level = 20 * math.log10(max(rms, 1e-6))
    peak_abs = float(np.max(np.abs(sample)))
    peak = 20 * math.log10(max(peak_abs, 1e-6))
    if peak_abs >= CLIP:
        return voiced, level, peak, "too_loud"
    if level < QUIET_DB:
        return voiced, level, peak, "too_quiet"
    return voiced, level, peak, None


class SampleStore:
    """The ``wake_samples`` folder; thread-safe."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def list(self) -> list[WakeSample]:
        with self._lock:
            files = list(self.folder.glob("*.wav")) if self.folder.is_dir() else []
            files.sort(key=lambda f: (f.stat().st_mtime_ns, f.stem))  # in the order they were recorded
            out = []
            for path in files:
                try:
                    with wave.open(str(path), "rb") as wav:
                        seconds = wav.getnframes() / float(wav.getframerate() or SAMPLE_RATE)
                except (OSError, EOFError, wave.Error):
                    continue
                created = dt.datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
                out.append(WakeSample(path.stem, created, round(seconds, 2)))
            return out

    def save(self, audio: np.ndarray) -> WakeSample:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            name, n = f"sample-{stamp}", 1
            while (self.folder / f"{name}.wav").exists():
                n += 1
                name = f"sample-{stamp}-{n}"
            path = self.folder / f"{name}.wav"
            tmp = path.with_suffix(".tmp")
            with wave.open(str(tmp), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes(pcm.tobytes())
            tmp.replace(path)
        log.info("wake sample saved (%.2f s)", audio.size / SAMPLE_RATE)
        created = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        return WakeSample(name, created, round(audio.size / SAMPLE_RATE, 2))

    def delete(self, sample_id: str) -> bool:
        if not _ID.match(sample_id):
            return False
        with self._lock:
            path = self.folder / f"{sample_id}.wav"
            if not path.is_file():
                return False
            path.unlink()
        log.info("wake sample deleted")
        return True

    def delete_all(self) -> int:
        with self._lock:
            files = list(self.folder.glob("*.wav")) if self.folder.is_dir() else []
            for path in files:
                path.unlink(missing_ok=True)
        log.info("all wake samples deleted (%d)", len(files))
        return len(files)

    def read(self, sample_id: str) -> np.ndarray | None:
        """A sample's audio for the preview (played by the app's player, never sent to a page)."""
        if not _ID.match(sample_id):
            return None
        path = self.folder / f"{sample_id}.wav"
        try:
            with wave.open(str(path), "rb") as wav:
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        except (OSError, EOFError, wave.Error):
            return None
        return pcm.astype(np.float32) / 32768.0
