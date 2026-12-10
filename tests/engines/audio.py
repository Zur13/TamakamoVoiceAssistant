# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio and model locations for the engine suites; never hard-coded, always from the environment.

- ``TAMAKAMO_TEST_MODELS``: a folder laid out like the prototype's ``models`` folder (``vad``,
  ``embedding``, ``kws-gigaspeech``, ``kws-zh-en``, ``vosk-small-ru``; ``piper-denis`` and
  ``piper-dmitri`` voices, if present, synthesise phrases). Without it the real engines are skipped.
- ``TAMAKAMO_TEST_AUDIO``: the prototype's ``testdata`` folder (synthesised speech: ``pieces`` with
  ``windows_jobs.json``, ``templates``). Without it checks on recorded speech are skipped.
"""

import json
import os
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest

SR = 16000
MODELS_ENV = "TAMAKAMO_TEST_MODELS"
AUDIO_ENV = "TAMAKAMO_TEST_AUDIO"


def _env_dir(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_dir() else None


def models_dir() -> Path | None:
    return _env_dir(MODELS_ENV)


def audio_dir() -> Path | None:
    return _env_dir(AUDIO_ENV)


def model(*parts: str) -> Path | None:
    """A path under the models folder, if the variable is set and the path exists."""
    root = models_dir()
    if root is None:
        return None
    path = root.joinpath(*parts)
    return path if path.exists() else None


def need_model(*parts: str) -> Path:
    path = model(*parts)
    if path is None:
        pytest.skip(f"{MODELS_ENV} does not hold {'/'.join(parts)}")
    return path


def need_audio() -> Path:
    path = audio_dir()
    if path is None:
        pytest.skip(f"{AUDIO_ENV} is not set")
    return path


# --- synthetic signals ----------------------------------------------------------------------------


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def tone(freq: float, seconds: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def noise(seconds: float, amplitude: float = 0.001, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amplitude * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def join(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])


def frames(audio: np.ndarray, size: int = 512) -> Iterator[tuple[int, np.ndarray]]:
    """``(offset, frame)`` pairs over ``audio``."""
    for offset in range(0, audio.size, size):
        yield offset, audio[offset : offset + size]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2, path.name
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return data.astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# --- the prototype's test set ---------------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    """One separately synthesised utterance of ``testdata/pieces``."""

    path: Path
    voice: str
    text: str

    @property
    def plain(self) -> str:
        """Text without stress marks, lower case."""
        return self.text.replace("́", "").lower()

    @property
    def wake_stress(self) -> str | None:
        """``ka`` (Тамака́мо, the app's stress), ``ma`` (Тама́камо) or None without the wake phrase."""
        t = self.text.lower()
        if "тамака́мо" in t:
            return "ka"
        if "тама́камо" in t:
            return "ma"
        return None

    @property
    def wake_only(self) -> bool:
        return self.wake_stress is not None and self.plain.strip() == "эй тамакамо"

    @property
    def italian(self) -> bool:
        return self.voice in ("Microsoft Cosimo", "Microsoft Elsa")


@cache
def pieces(root: Path) -> tuple[Piece, ...]:
    jobs = json.loads((root / "pieces" / "windows_jobs.json").read_text(encoding="utf-8"))
    out = []
    for job in jobs:
        path = root / "pieces" / Path(job["path"]).name
        if path.is_file():
            out.append(Piece(path, job["voice"], job["text"]))
    return tuple(out)


# --- phrases synthesised with Piper voices from the models folder ---------------------------------


def _lowpass(x: np.ndarray, cutoff: float, rate: int, taps: int = 63) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff / rate * n) * np.hamming(taps)
    return np.convolve(x, h / h.sum(), mode="same")


def resample(x: np.ndarray, rate: int) -> np.ndarray:
    """To 16 kHz: low-pass below the new Nyquist frequency, then linear interpolation."""
    if rate == SR:
        return x.astype(np.float32)
    x = _lowpass(x.astype(np.float64), 0.45 * SR, rate)
    t = np.arange(int(x.size * SR / rate)) * rate / SR
    return np.interp(t, np.arange(x.size), x).astype(np.float32)


class Speaker:
    """A Piper voice (``piper-tts``, the project's synthesiser library)."""

    def __init__(self, onnx: Path) -> None:
        from piper_tts import PiperVoice

        self.name = onnx.stem
        self._voice = PiperVoice.load(onnx)
        self._rate = int(self._voice.config.sample_rate)

    def say(self, text: str, length_scale: float = 1.0) -> np.ndarray:
        from piper_tts import SynthesisConfig

        config = SynthesisConfig(length_scale=length_scale, noise_scale=0.0, noise_w_scale=0.0)
        chunks = list(self._voice.synthesize(text, syn_config=config))
        audio = np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(0, np.float32)
        return 0.5 * resample(audio, self._rate)


@cache
def speakers() -> tuple[Speaker, ...]:
    """Russian Piper voices found under the models folder (none without the variable)."""
    root = models_dir()
    if root is None:
        return ()
    found = []
    for folder in ("piper-denis", "piper-dmitri"):
        onnx = next(iter(sorted((root / folder).rglob("*.onnx"))), None) if (root / folder).is_dir() else None
        if onnx is not None and onnx.with_suffix(".onnx.json").is_file():
            found.append(Speaker(onnx))
    return tuple(found)


def need_speakers() -> tuple[Speaker, ...]:
    found = speakers()
    if not found:
        pytest.skip(f"{MODELS_ENV} holds no Piper voice (piper-denis, piper-dmitri)")
    return found
