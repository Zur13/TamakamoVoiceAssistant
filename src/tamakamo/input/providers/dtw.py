# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``dtw`` (kind ``wake_detector``): the wake phrase by matching the user's samples (FRS-7).

Method of local-wake, ported from the prototype: every 80 ms the speech-embedding model turns the latest
0.775 s of audio into one 96-dimensional vector; the latest vectors are compared with each sample's
vectors by dynamic time warping over the cosine distance. Language-independent and without training, but
bound to the voice and microphone of the samples, so the user records them (wizard, stage 3).

Samples are WAV files (16 kHz mono PCM) in a folder given to the constructor; ``reload_samples`` reads it
again after the wizard has changed it. Without samples the detector never triggers (section 6.5).
``Detection.score`` is the DTW distance (lower is closer; a trigger needs less than ``threshold``),
``Detection.sample`` the sample's file stem.
"""

import logging
import threading
import wave
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import SAMPLE_RATE, Detection

log = logging.getLogger(__name__)

CHUNK = 1280
"""Step: one new vector per 80 ms."""
SPAN = 12400
"""Samples the model needs for one vector (0.775 s)."""
MODEL_NAME = "speech-embedding.onnx"

DESCRIPTOR = ProviderDescriptor(
    id="dtw",
    kind="wake_detector",
    api=1,
    title="Wake phrase samples",
    settings=(
        SettingSpec("threshold", "number", "Match distance threshold", default=0.08, advanced=True),
        SettingSpec("rms_gate", "number", "Quietest level compared", default=0.005, advanced=True),
    ),
    requires_components=("wake_embedding",),
)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW over the cosine distance with both ends pinned, divided by ``len(a) + len(b)``."""
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    cost = (1.0 - a @ b.T).tolist()
    previous = np.cumsum(cost[0]).tolist()
    for row in cost[1:]:
        current = [previous[0] + row[0]]
        for j in range(1, len(row)):
            current.append(row[j] + min(previous[j - 1], current[j - 1], previous[j]))
        previous = current
    return float(previous[-1]) / (len(a) + len(b))


def read_wav(path: Path) -> np.ndarray:
    """Mono float32 in [-1, 1] at 16 kHz from a PCM WAV file; other rates are refused."""
    with wave.open(str(path), "rb") as w:
        rate, channels, width, count = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(count)
    if rate != SAMPLE_RATE:
        raise ValueError(f"sample rate {rate}")
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"sample width {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32)


def find_model(model_dir: Path) -> Path:
    """``model_dir`` may be the model file or the ``wake_embedding`` component folder."""
    if model_dir.is_file():
        return model_dir
    found = sorted(model_dir.rglob(MODEL_NAME)) if model_dir.is_dir() else []
    if not found:
        raise ProviderError("no_model", f"{MODEL_NAME} not found")
    return found[0]


class Embedder:
    """Speech embedding: ``(T, 96)``, one vector per 80 ms of the input."""

    def __init__(self, model: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises its own types
            raise ProviderError("invalid_model", type(exc).__name__) from exc
        self._input = self._session.get_inputs()[0].name

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size < SPAN:
            pad = SPAN - x.size
            x = np.pad(x, (pad // 2, pad - pad // 2))
        out = self._session.run(None, {self._input: x[None]})[0]
        return np.asarray(out, dtype=np.float32).reshape(out.shape[1], -1)


class DtwWakeDetector:
    """``WakeDetector`` over the user's samples; thread-safe."""

    def __init__(
        self,
        model: Path,
        samples_dir: Path,
        *,
        threshold: float = 0.08,
        rms_gate: float = 0.005,
        name: str = "dtw",
    ) -> None:
        self.name = name
        self.threshold = float(threshold)
        self.rms_gate = float(rms_gate)
        self.samples_dir = Path(samples_dir)
        self._embed = Embedder(model)
        self._lock = threading.Lock()
        self._samples: list[tuple[str, np.ndarray]] = []
        self.last_score: float | None = None
        """Best distance of the latest step, for diagnostics; None without a comparison."""
        self.reload_samples()

    @property
    def count(self) -> int:
        """Number of loaded samples."""
        return len(self._samples)

    def reload_samples(self) -> int:
        """Read the samples folder again; unreadable files are skipped. Returns the sample count."""
        files = sorted(self.samples_dir.glob("*.wav")) if self.samples_dir.is_dir() else []
        loaded: list[tuple[str, np.ndarray]] = []
        for path in files:
            try:
                loaded.append((path.stem, self._embed(read_wav(path))))
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                log.warning("wake sample skipped: %s (%s)", path.name, type(exc).__name__)
        with self._lock:
            self._samples = loaded
            self._longest = max((len(v) for _, v in loaded), default=1)
            self._reset_locked()
        log.info("dtw: %d samples loaded", len(loaded))
        return len(loaded)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._audio = np.zeros(SPAN, dtype=np.float32)
        self._filled = 0
        self._fresh = 0
        size = max(2, self._longest)
        self._vectors: deque[np.ndarray] = deque(maxlen=size)
        self._levels: deque[float] = deque(maxlen=size)
        self.last_score = None

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        with self._lock:
            if not self._samples:
                return None
            found: Detection | None = None
            offset = 0
            while offset < samples.size:
                take = min(CHUNK - self._fresh, samples.size - offset)
                self._audio = np.concatenate((self._audio[take:], samples[offset : offset + take]))
                self._filled = min(SPAN, self._filled + take)
                self._fresh += take
                offset += take
                if self._fresh == CHUNK:
                    self._fresh = 0
                    if self._filled == SPAN:
                        hit = self._step(position + offset)
                        if hit is not None and found is None:
                            found = hit
            return found

    def _step(self, position: int) -> Detection | None:
        self._vectors.append(self._embed(self._audio)[-1])
        self._levels.append(float(np.sqrt(np.mean(np.square(self._audio[-CHUNK:])))))
        vectors = list(self._vectors)
        levels = list(self._levels)
        best: tuple[float, str] | None = None
        for label, sample in self._samples:
            # A window one vector shorter than the sample misses less (prototype finding).
            size = max(2, len(sample) - 1) if len(sample) > 2 else len(sample)
            if len(vectors) < size:
                continue
            if max(levels[-size:]) < self.rms_gate:
                continue  # silence is never compared
            distance = dtw_distance(np.stack(vectors[-size:]), sample)
            if best is None or distance < best[0]:
                best = (distance, label)
        self.last_score = None if best is None else best[0]
        if best is None or best[0] >= self.threshold:
            return None
        return Detection(self.name, position, score=round(best[0], 4), sample=best[1])


def create(settings: Mapping[str, Any], model_dir: Path, samples_dir: Path) -> DtwWakeDetector:
    """Factory; ``model_dir``: the ``wake_embedding`` component folder; ``samples_dir``: ``wake_samples``."""
    return DtwWakeDetector(
        find_model(Path(model_dir)),
        Path(samples_dir),
        threshold=float(settings.get("threshold", 0.08)),
        rms_gate=float(settings.get("rms_gate", 0.005)),
    )
