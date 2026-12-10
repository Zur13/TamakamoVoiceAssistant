# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Data recogniser ``faster_whisper`` (provider kind ``data_recognizer``; D14, DL-8, section 9).

GPU: large-v3-turbo ``int8_float16`` by default; CPU: small ``int8``. The device comes from the GPU
probe (``tamakamo.input.gpu_probe``): this provider never probes the GPU itself, and in GPU mode it
loads cuBLAS by full path before ``ctranslate2`` is imported. The language is always set, one pass;
the model loads from its component folder only (never the network) and gets one warm-up call.
"""

import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.input import SAMPLE_RATE, Transcript

log = logging.getLogger(__name__)

DESCRIPTOR = ProviderDescriptor(
    id="faster_whisper",
    kind="data_recognizer",
    api=1,
    title="faster-whisper",
    settings=(
        SettingSpec("device", "choice", "Device", default="auto", choices=("auto", "gpu", "cpu")),
        SettingSpec("model", "string", "Model component", default="auto"),
        SettingSpec("compute_type", "choice", "Compute type", default="auto",
                    choices=("auto", "int8", "int8_float16", "float16", "float32")),  # fmt: skip
    ),
    requires_components=("data_recognizer",),
)

DEFAULT_COMPUTE = {"cuda": "int8_float16", "cpu": "int8"}


class FasterWhisperRecognizer:
    """Contract ``DataRecognizer``. Thread-safe: one transcription at a time."""

    def __init__(
        self,
        model_dir: Path,
        device: str,
        *,
        compute_type: str = "auto",
        cublas_dir: Path | None = None,
        cpu_threads: int = 4,
        model_factory: Any = None,
    ) -> None:
        if device not in ("cuda", "cpu"):
            raise ValueError("device must be cuda or cpu")
        os.environ["HF_HUB_OFFLINE"] = "1"  # components only, never the network (DL-7)
        if device == "cuda" and cublas_dir is not None and model_factory is None:
            from tamakamo.input.providers.faster_whisper.cublas import load_cublas

            load_cublas(cublas_dir)
        if compute_type == "auto":
            compute_type = DEFAULT_COMPUTE[device]
        elif device == "cuda" and compute_type == "int8":
            compute_type = "int8_float16"  # section 9: on the GPU int8 becomes int8_float16
        self.device = device
        self.compute_type = compute_type
        self._beam = 5 if device == "cuda" else 1
        self._lock = threading.Lock()
        if model_factory is None:
            from faster_whisper import WhisperModel

            model_factory = WhisperModel
        self._model = model_factory(
            str(model_dir), device=device, compute_type=compute_type, cpu_threads=cpu_threads, local_files_only=True
        )
        languages = getattr(self._model, "supported_languages", None) or ()
        self.languages: frozenset[str] = frozenset(languages)
        self._warm_up()

    def _warm_up(self) -> None:
        try:
            self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "en")
        except Exception as exc:  # noqa: BLE001 - a failed warm-up is logged; the first request retries
            log.warning("data recogniser warm-up failed (%s)", type(exc).__name__)

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript:
        with self._lock:
            segments, _ = self._model.transcribe(
                np.asarray(audio, dtype=np.float32),
                language=language,
                beam_size=self._beam,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = "".join(segment.text for segment in segments)
        return Transcript(" ".join(text.split()), language)


def create(settings: Mapping[str, Any], model_dir: Path, device: str, cublas_dir: Path | None = None) -> FasterWhisperRecognizer:
    """Factory for the registry; ``device`` is the GPU probe's decision (``cuda`` or ``cpu``)."""
    return FasterWhisperRecognizer(model_dir, device, compute_type=str(settings.get("compute_type", "auto")), cublas_dir=cublas_dir)
