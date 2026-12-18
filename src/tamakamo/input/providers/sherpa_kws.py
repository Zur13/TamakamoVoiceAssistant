# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``sherpa_kws`` (kind ``wake_detector``): "Hey Tamakamo" by sherpa-onnx keyword spotting.

Open-vocabulary keyword spotting without training: the phrase is written as model tokens in keyword
files shipped next to this module (A6: stress on "KA", with and without the initial "h"):

- ``sherpa_kws_gigaspeech.txt`` for the English BPE model ``kws-gigaspeech`` (required);
- ``sherpa_kws_zh_en.txt`` for the phone model ``kws-zh-en`` (optional; its licence status is unknown,
  the user downloads it separately, section 4.3).

One line per spelling: model tokens and one ``@label``; UTF-8 without BOM. The library gives no score,
only the label of the spelling that fired: ``Detection.score`` is 1.0 and ``Detection.sample`` the
label, prefixed by the model (``gigaspeech:ey_tamakamo``). ``phrase_end`` is unknown (None); detections
come about 0.3-0.45 s after the phrase.

Thresholds, beam width and the second stream are the prototype's tuning. One continuous stream misses
the phrase depending on where it starts relative to the decoder state, so after a pause the pipeline may
call ``on_speech_onset(preroll, position)`` (not part of the contract): a fresh stream then gets the
audio before the speech and runs beside the continuous one until the next onset; a trigger of either
counts. Without that call the detector works on the continuous stream alone, with fewer triggers.
"""

import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import SAMPLE_RATE, Detection
from tamakamo.input.providers import sherpa_runtime

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GIGASPEECH_KEYWORDS = HERE / "sherpa_kws_gigaspeech.txt"
ZH_EN_KEYWORDS = HERE / "sherpa_kws_zh_en.txt"


@dataclass(frozen=True, slots=True)
class SpotterTuning:
    threshold: float
    score: float
    max_active_paths: int


# Prototype tuning (RESULTS.md "Ключевая фраза"): a beam of 4, the library default, lost most triggers.
GIGASPEECH_TUNING = SpotterTuning(threshold=0.1, score=2.0, max_active_paths=8)
ZH_EN_TUNING = SpotterTuning(threshold=0.15, score=1.5, max_active_paths=16)


def _tuning_settings(prefix: str, tuning: SpotterTuning) -> SettingSpec:
    return SettingSpec(
        prefix,
        "group",
        advanced=True,
        settings=(
            SettingSpec("threshold", "number", "Trigger threshold (lower triggers more)", default=tuning.threshold),
            SettingSpec("score", "number", "Keyword boost (higher triggers more)", default=tuning.score),
            SettingSpec("max_active_paths", "number", "Beam width", default=tuning.max_active_paths),
        ),
    )


DESCRIPTOR = ProviderDescriptor(
    id="sherpa_kws",
    kind="wake_detector",
    api=1,
    title="Keyword spotting",
    settings=(
        _tuning_settings("gigaspeech", GIGASPEECH_TUNING),
        _tuning_settings("zh_en", ZH_EN_TUNING),
    ),
    requires_components=("wake_kws",),
)


def find_model_file(model_dir: Path, kind: str) -> Path:
    """encoder, decoder, joiner: chunk-8 first (less delay); int8 for encoder and joiner, float decoder."""
    found = sorted(model_dir.rglob(f"{kind}*.onnx"))
    if not found:
        raise ProviderError("no_model", f"{kind}*.onnx not found")

    def rank(path: Path) -> tuple[bool, bool]:
        int8 = path.name.endswith(".int8.onnx")
        return ("chunk-8-" not in path.name, int8 if kind == "decoder" else not int8)

    return min(found, key=rank)


def check_keywords(keywords_file: Path, tokens_file: Path) -> list[str]:
    """Validate before sherpa-onnx sees the file: on a bad file the library ends the process."""
    raw = keywords_file.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ProviderError("invalid_keywords", f"{keywords_file.name}: BOM")
    tokens = {line.split()[0] for line in tokens_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    labels: list[str] = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        label = [p[1:] for p in parts if p.startswith("@")]
        units = [p for p in parts if p[0] not in "@:#"]
        if len(label) != 1 or not label[0] or not units:
            raise ProviderError("invalid_keywords", f"{keywords_file.name}:{number}: tokens and one @label needed")
        if any(u not in tokens for u in units):
            raise ProviderError("invalid_keywords", f"{keywords_file.name}:{number}: token not in the model")
        labels.append(label[0])
    if not labels:
        raise ProviderError("invalid_keywords", f"{keywords_file.name}: no keyword")
    return labels


class Spotter:
    """One keyword model with its continuous stream and its onset stream. Not thread-safe by itself."""

    def __init__(self, label: str, model_dir: Path, keywords_file: Path, tuning: SpotterTuning) -> None:
        sherpa_runtime.require()
        self.label = label
        tokens = next(iter(sorted(model_dir.rglob("tokens.txt"))), None) if model_dir.is_dir() else None
        if tokens is None:
            raise ProviderError("no_model", "tokens.txt not found")
        self.keywords = check_keywords(keywords_file, tokens)
        try:
            self._spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens),
                encoder=str(find_model_file(model_dir, "encoder")),
                decoder=str(find_model_file(model_dir, "decoder")),
                joiner=str(find_model_file(model_dir, "joiner")),
                keywords_file=str(keywords_file),
                keywords_score=float(tuning.score),
                keywords_threshold=float(tuning.threshold),
                max_active_paths=int(tuning.max_active_paths),
                num_threads=1,
            )
        except (RuntimeError, ValueError) as exc:
            raise ProviderError("invalid_model", type(exc).__name__) from exc
        self.reset()

    def reset(self) -> None:
        self._stream = self._spotter.create_stream()
        self._onset: Any = None
        self._pending: str | None = None

    def _run(self, stream: Any, samples: np.ndarray) -> str | None:
        stream.accept_waveform(SAMPLE_RATE, samples)
        found = None
        while self._spotter.is_ready(stream):
            self._spotter.decode_stream(stream)
            # The result is given once and is lost at the next decoder step.
            keyword = self._spotter.get_result(stream)
            if keyword:
                found = keyword
                self._spotter.reset_stream(stream)
        return found

    def onset(self, preroll: np.ndarray) -> None:
        self._onset = self._spotter.create_stream()
        if preroll.size:
            found = self._run(self._onset, preroll)
            if found:
                self._pending = found

    def feed(self, samples: np.ndarray) -> str | None:
        found, self._pending = self._pending, None
        for stream in (self._stream, self._onset):
            if stream is None:
                continue
            keyword = self._run(stream, samples)
            if keyword and found is None:
                found = keyword
        return found


class SherpaKwsDetector:
    """``WakeDetector`` over one or two keyword models; thread-safe."""

    def __init__(self, spotters: Sequence[Spotter], *, name: str = "sherpa_kws") -> None:
        if not spotters:
            raise ValueError("at least one keyword model is needed")
        self.name = name
        self._spotters = list(spotters)
        self._lock = threading.Lock()

    @property
    def models(self) -> list[str]:
        return [s.label for s in self._spotters]

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return None
        with self._lock:
            found: Detection | None = None
            for spotter in self._spotters:
                keyword = spotter.feed(samples)
                if keyword and found is None:
                    found = Detection(self.name, position + samples.size, 1.0, sample=f"{spotter.label}:{keyword}")
            return found

    def on_speech_onset(self, preroll: np.ndarray, position: int) -> None:
        """Speech starts at ``position`` after a pause; ``preroll``: the audio just before it.

        A trigger inside the preroll is reported by the next ``feed``.
        """
        samples = np.asarray(preroll, dtype=np.float32).reshape(-1)
        with self._lock:
            for spotter in self._spotters:
                spotter.onset(samples)

    def reset(self) -> None:
        with self._lock:
            for spotter in self._spotters:
                spotter.reset()


def _tuning(settings: Mapping[str, Any], key: str, default: SpotterTuning) -> SpotterTuning:
    values = settings.get(key) or {}
    return SpotterTuning(
        threshold=float(values.get("threshold", default.threshold)),
        score=float(values.get("score", default.score)),
        max_active_paths=int(values.get("max_active_paths", default.max_active_paths)),
    )


def create(settings: Mapping[str, Any], model_dir: Path, zh_en_dir: Path | None = None) -> SherpaKwsDetector:
    """Factory; ``model_dir``: the ``kws-gigaspeech`` component folder; ``zh_en_dir``: ``kws-zh-en`` if installed."""
    spotters = [Spotter("gigaspeech", Path(model_dir), GIGASPEECH_KEYWORDS, _tuning(settings, "gigaspeech", GIGASPEECH_TUNING))]
    if zh_en_dir is not None:
        try:
            spotters.append(Spotter("zh_en", Path(zh_en_dir), ZH_EN_KEYWORDS, _tuning(settings, "zh_en", ZH_EN_TUNING)))
        except ProviderError as exc:  # the optional model must not take the required one down
            log.warning("sherpa_kws: kws-zh-en not used (%s)", exc.code)
    log.info("sherpa_kws: %d keyword models", len(spotters))
    return SherpaKwsDetector(spotters)
