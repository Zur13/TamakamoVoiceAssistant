# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shipped cue sounds (RUN-3, architecture 4.6): short, quiet, non-verbal and distinct.

They are generated here, so no third-party licence applies. Each is at most about 0.3 s. A user WAV
file in ``%APPDATA%\\Tamakamo\\sounds\\`` can replace one (loaded at stage 3); its peak is limited to
the shipped cues' peak.
"""

import logging
import re
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RATE = 16000
PEAK = 0.35
MAX_USER_S = 2.0
"""A user cue is short (RSP-3): longer files are cut."""
USER_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}\.wav$")

SHIPPED = ("tick", "click", "low", "drop", "chime")


def _tone(freqs: list[float], seconds: float, decay: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    wave = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    envelope = np.exp(-t * decay) * np.minimum(1.0, t * 400)  # 2.5 ms attack, no click at the start
    return (wave * envelope).astype(np.float32)


def _sweep(f0: float, f1: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * seconds))
    envelope = np.sin(np.pi * t / seconds) ** 2
    return (np.sin(phase) * envelope).astype(np.float32)


def read_user_sound(path: Path) -> np.ndarray:
    """A user WAV (8/16-bit PCM, mono or stereo, any rate) as a cue: mono, ``RATE``, at most
    ``MAX_USER_S``, peak no higher than the shipped cues. Raises ``ValueError`` if unreadable."""
    from tamakamo.output.player import resample

    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.readframes(min(wav.getnframes(), int(rate * MAX_USER_S)))
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError("not a readable WAV file") from exc
    if width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError("only 8- or 16-bit PCM")
    if channels > 1:
        samples = samples[: samples.size // channels * channels].reshape(-1, channels).mean(axis=1)
    if samples.size == 0 or rate <= 0:
        raise ValueError("empty")
    if rate != RATE:
        samples = resample(samples, rate, RATE)
    peak = float(np.max(np.abs(samples))) or 1.0
    return (samples * min(1.0, PEAK / peak)).astype(np.float32)


def cue_sound(name: str, user_dir: Path | None = None) -> np.ndarray:
    """A shipped cue at ``RATE``, peak ``PEAK``, or a user WAV from ``user_dir`` (``name.wav``).
    Unknown names and unreadable files give the shared ``chime``."""
    if name.lower().endswith(".wav"):
        if user_dir is not None and USER_NAME.match(name):
            try:
                return read_user_sound(user_dir / name)
            except ValueError as exc:
                log.warning("user cue sound not used (%s)", exc)
        name = "chime"
    if name == "tick":
        samples = _tone([2400.0], 0.05, 90.0)
    elif name == "click":
        samples = np.concatenate([_tone([1500.0], 0.035, 120.0), np.zeros(int(0.03 * RATE), np.float32), _tone([1900.0], 0.04, 110.0)])
    elif name == "low":
        samples = _tone([330.0, 495.0], 0.22, 14.0)
    elif name == "drop":
        samples = _sweep(880.0, 440.0, 0.25)
    else:
        samples = np.concatenate([_tone([880.0, 1320.0], 0.12, 18.0), _tone([1175.0, 1760.0], 0.16, 16.0)])
    peak = float(np.max(np.abs(samples))) or 1.0
    return (samples * (PEAK / peak)).astype(np.float32)
