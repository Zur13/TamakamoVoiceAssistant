# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``silero`` (kind ``vad``): Silero VAD through sherpa-onnx's ``VoiceActivityDetector``.

The library gives a speech flag, not a probability, so ``speech_prob`` returns 1.0 while the detector is
inside a speech segment and 0.0 otherwise; any threshold between 0 and 1 reads it. The detector works on
windows of 512 samples; a frame of another size is buffered, and the answer reflects all complete windows
fed so far. Short ``min_speech``/``min_silence`` durations (0.1 s) let the pipeline see a pause at once;
longer waits are the pipeline's own (ported from the prototype).
"""

import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import SAMPLE_RATE
from tamakamo.input.providers import sherpa_runtime

log = logging.getLogger(__name__)

WINDOW = 512
MAX_SPEECH_S = 20.0
BUFFER_S = 30.0
MODEL_NAME = "silero_vad.onnx"

DESCRIPTOR = ProviderDescriptor(
    id="silero",
    kind="vad",
    api=1,
    title="Silero VAD",
    settings=(
        SettingSpec("threshold", "number", "Speech threshold", default=0.5, advanced=True),
        SettingSpec("min_speech_s", "number", "Shortest speech, seconds", default=0.1, advanced=True),
        SettingSpec("min_silence_s", "number", "Shortest pause, seconds", default=0.1, advanced=True),
    ),
    requires_components=("vad",),
)


def find_model(model_dir: Path) -> Path:
    """``model_dir`` may be the model file itself or a component folder holding ``silero_vad.onnx``."""
    if model_dir.is_file():
        return model_dir
    found = sorted(model_dir.rglob(MODEL_NAME)) if model_dir.is_dir() else []
    if not found:
        raise ProviderError("no_model", f"{MODEL_NAME} not found")
    return found[0]


class SileroVad:
    """``Vad``; thread-safe."""

    def __init__(self, model: Path, *, threshold: float = 0.5, min_speech_s: float = 0.1, min_silence_s: float = 0.1) -> None:
        sherpa_runtime.require()
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model)
        config.silero_vad.threshold = float(threshold)
        config.silero_vad.min_speech_duration = float(min_speech_s)
        config.silero_vad.min_silence_duration = float(min_silence_s)
        config.silero_vad.max_speech_duration = MAX_SPEECH_S
        config.silero_vad.window_size = WINDOW
        config.sample_rate = SAMPLE_RATE
        config.num_threads = 1
        if not model.is_file() or not config.validate():
            raise ProviderError("invalid_model", "silero VAD configuration rejected")
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=BUFFER_S)
        self._rest = np.zeros(0, dtype=np.float32)
        self._speech = False
        self._lock = threading.Lock()

    def speech_prob(self, frame: np.ndarray) -> float:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        with self._lock:
            rest = np.concatenate((self._rest, samples)) if self._rest.size else samples
            whole = rest.size - rest.size % WINDOW
            for begin in range(0, whole, WINDOW):
                self._vad.accept_waveform(rest[begin : begin + WINDOW])
            self._rest = rest[whole:].copy()
            if whole:
                while not self._vad.empty():
                    self._vad.pop()  # finished segments are not needed, but they pile up otherwise
                self._speech = bool(self._vad.is_speech_detected())
            return 1.0 if self._speech else 0.0

    def reset(self) -> None:
        with self._lock:
            self._vad.reset()
            self._rest = np.zeros(0, dtype=np.float32)
            self._speech = False


def create(settings: Mapping[str, Any], model_dir: Path) -> SileroVad:
    """Factory for the registry; ``model_dir``: the ``vad`` component folder (or the model file)."""
    return SileroVad(
        find_model(Path(model_dir)),
        threshold=float(settings.get("threshold", 0.5)),
        min_speech_s=float(settings.get("min_speech_s", 0.1)),
        min_silence_s=float(settings.get("min_silence_s", 0.1)),
    )
