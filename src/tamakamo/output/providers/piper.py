# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthesiser ``piper`` (provider kind ``synthesizer``; D23, section 4.2 ``output.voices``, LNG-6).

Built on ``piper-tts`` 1.9, imported as ``piper_tts`` (the package's own name; ``piper`` is its
deprecated alias, to be removed in piper 2.0). The import takes seconds (onnxruntime), so it happens
at the first voice load, never at app start.

**Voices** are catalog components of kind ``voice``: ``ComponentStore.path(component_id)`` is a folder
with ``<name>.onnx``, ``<name>.onnx.json`` and ``MODEL_CARD``. ``voices()`` lists the installed ones
among the ids the provider was given (``VoiceInfo.voice_id`` is the component id; ``language`` the app's
language key, the primary subtag, from the config's ``language.family``, else ``language.code``, else
``espeak.voice``; sample rate and speaker count from the config). Only phoneme types ``espeak`` and
``text`` are accepted: piper's ``pinyin`` downloads a model from the network on first use (SEC-1,
ARC-10), and the other types need packages the app does not ship.

**Voice ids with a speaker.** ``synthesize`` takes a component id, or ``<component id>#<speaker>`` for
one speaker of a multi-speaker voice. ``output.voices`` entries ``{id, speaker}`` become such ids
through ``voice_from_setting``. Without a speaker, or with one the voice lacks (logged once), the
voice's default speaker speaks; a single-speaker voice ignores the speaker.

**Loading.** A voice loads on first use (``PiperVoice.load`` on the CPU with the config next to the
model) and stays loaded; ``release`` drops loaded voices when a component is removed or updated. A voice
that fails to load is not tried again until its model file changes.

**Synthesis** yields one ``AudioChunk`` per sentence as piper produces it: mono ``float32`` at the
voice's rate (normalised by piper to full scale).

**Failures.** ``synthesize`` never raises: a missing, broken or failing voice yields nothing (or stops
after the sentences already yielded) and logs a code with the component id. Text never reaches the log
(SEC-3); piper's own logger, which logs the text at debug level, is held at INFO.

Threads: thread-safe. Loading is serialised per voice; synthesis runs on the caller's thread.
"""

import functools
import json
import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tamakamo.contracts.components import ComponentStore
from tamakamo.contracts.descriptors import ProviderDescriptor
from tamakamo.contracts.output import AudioChunk, VoiceInfo

log = logging.getLogger(__name__)

DESCRIPTOR = ProviderDescriptor(
    id="piper",
    kind="synthesizer",
    api=1,
    title="Piper",
    locality="local",
    capabilities=("multi_speaker",),
    settings=(),
    requires_components=("voice",),
)

SPEAKER_SEPARATOR = "#"
SUPPORTED_PHONEME_TYPES = frozenset({"espeak", "text"})


def _piper() -> Any:
    import piper_tts

    return piper_tts


def _quiet_piper_log() -> None:
    """piper logs the text it synthesises at debug level; never let that through (SEC-3)."""
    logger = logging.getLogger("piper_tts")
    if logger.level == logging.NOTSET or logger.level < logging.INFO:
        logger.setLevel(logging.INFO)


# --- voice ids -----------------------------------------------------------------------------------------


def voice_id(component_id: str, speaker: int | None = None) -> str:
    """The voice id ``synthesize`` takes: the component id, with ``#<speaker>`` for a speaker."""
    return component_id if speaker is None else f"{component_id}{SPEAKER_SEPARATOR}{int(speaker)}"


def split_voice_id(value: str) -> tuple[str, int | None]:
    """``(component id, speaker or None)``; an id without a numeric ``#<speaker>`` tail is a component id."""
    component, separator, tail = value.rpartition(SPEAKER_SEPARATOR)
    if separator and component and tail.isdigit():
        return component, int(tail)
    return value, None


def voice_from_setting(value: Any) -> str | None:
    """An ``output.voices`` entry (a component id, or ``{id, speaker}``) as a voice id; None if empty."""
    if isinstance(value, str):
        return value or None
    if isinstance(value, Mapping):
        component = value.get("id")
        if not isinstance(component, str) or not component:
            return None
        speaker = value.get("speaker")
        if isinstance(speaker, int) and not isinstance(speaker, bool) and speaker >= 0:
            return voice_id(component, speaker)
        return component
    return None


# --- voice files ---------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VoiceFiles:
    model: Path
    config: Path


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    """What the provider reads from ``<name>.onnx.json`` without loading the model."""

    files: VoiceFiles
    language: str
    sample_rate: int
    speakers: int
    phoneme_type: str


def find_voice_files(folder: Path) -> VoiceFiles | None:
    """The first ``<name>.onnx`` (by name) that has its ``<name>.onnx.json`` next to it."""
    try:
        models = sorted(p for p in folder.glob("*.onnx") if p.is_file() and p.with_name(p.name + ".json").is_file())
    except OSError:
        return None
    if not models:
        return None
    return VoiceFiles(models[0], models[0].with_name(models[0].name + ".json"))


def language_key(config: Mapping[str, Any]) -> str | None:
    """The app's language key (BCP 47 primary subtag) of a Piper voice config."""
    language = config.get("language")
    if isinstance(language, Mapping):
        family = language.get("family")
        if isinstance(family, str) and family:
            return family.lower()
        code = language.get("code")
        if isinstance(code, str) and code:
            return code.replace("-", "_").split("_")[0].lower()
    espeak = config.get("espeak")
    if isinstance(espeak, Mapping):
        voice = espeak.get("voice")
        if isinstance(voice, str) and voice:
            return voice.replace("_", "-").split("-")[0].lower()
    return None


def read_voice_config(folder: Path) -> VoiceConfig:
    """Raises ``FileNotFoundError`` without a model and its config, ``ValueError`` for a bad config."""
    files = find_voice_files(folder)
    if files is None:
        raise FileNotFoundError("no voice model")
    try:
        config = json.loads(files.config.read_text(encoding="utf-8"))
        language = language_key(config)
        sample_rate = int(config["audio"]["sample_rate"])
        speakers = max(1, int(config.get("num_speakers", 1)))
        phoneme_type = str(config.get("phoneme_type", "espeak"))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("bad voice config") from exc
    if language is None or sample_rate <= 0:
        raise ValueError("bad voice config")
    return VoiceConfig(files, language, sample_rate, speakers, phoneme_type)


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True, slots=True)
class _Loaded:
    voice: Any  # piper_tts.PiperVoice
    sample_rate: int
    speakers: int


# --- the provider --------------------------------------------------------------------------------------


class PiperSynthesizer:
    """Contract ``Synthesizer``.

    ``voice_ids``: the component ids (or voice ids) this provider serves, or a callable giving them
    (for example from ``output.voices`` through ``voice_from_setting``), read at each ``voices()``.
    """

    descriptor = DESCRIPTOR

    def __init__(self, store: ComponentStore, voice_ids: Callable[[], Iterable[str]] | Iterable[str] = ()) -> None:
        self._store = store
        if callable(voice_ids):
            self._voice_ids: Callable[[], Iterable[str]] = voice_ids
        else:
            fixed = tuple(voice_ids)
            self._voice_ids = lambda: fixed
        self._lock = threading.Lock()
        self._loaded: dict[str, _Loaded] = {}
        self._gates: dict[str, threading.Lock] = {}
        self._failed: dict[str, tuple[int, int] | None] = {}  # component id -> model signature at failure
        self._warned: set[tuple[str, str]] = set()

    def voices(self) -> list[VoiceInfo]:
        """The installed voices among the given ids, with language, rate and speakers from the config."""
        out: list[VoiceInfo] = []
        seen: set[str] = set()
        try:
            ids = list(self._voice_ids())
        except Exception as exc:  # noqa: BLE001
            self._warn("*", "voice_ids_failed", exc)
            return out
        for value in ids:
            if not isinstance(value, str) or not value:
                continue
            component, _ = split_voice_id(value)
            if component in seen:
                continue
            seen.add(component)
            config = self._config(component)
            if config is not None:
                out.append(VoiceInfo(component, config.language, config.sample_rate, config.speakers))
        return out

    def synthesize(self, text: str, voice_id: str) -> Iterator[AudioChunk]:
        """One chunk per sentence; nothing for a voice that is missing or fails (logged, never raised)."""
        component, speaker = split_voice_id(voice_id)
        loaded = self._voice(component)
        if loaded is None:
            return
        if loaded.speakers <= 1:
            speaker = None
        elif speaker is not None and speaker >= loaded.speakers:
            self._warn(component, "speaker_out_of_range")
            speaker = None
        try:
            options = _piper().SynthesisConfig(speaker_id=speaker)
            for chunk in loaded.voice.synthesize(text, syn_config=options):
                samples = np.asarray(chunk.audio_float_array, dtype=np.float32).reshape(-1)
                if samples.size:
                    yield AudioChunk(samples, int(chunk.sample_rate or loaded.sample_rate))
        except Exception as exc:  # noqa: BLE001 - a failing voice yields nothing more (NFR-5)
            log.warning("piper: synthesis_failed (%s, %s)", component, type(exc).__name__)

    def release(self, component_id: str | None = None) -> None:
        """Drop a loaded voice (all with None), e.g. after its component was removed or updated."""
        with self._lock:
            if component_id is None:
                self._loaded.clear()
                self._failed.clear()
                self._warned.clear()
            else:
                self._loaded.pop(component_id, None)
                self._failed.pop(component_id, None)
                self._warned = {w for w in self._warned if w[0] != component_id}

    # --- internals -----------------------------------------------------------------------------------

    def _config(self, component: str) -> VoiceConfig | None:
        try:
            folder = self._store.path(component)
        except Exception as exc:  # noqa: BLE001
            self._warn(component, "store_failed", exc)
            return None
        if folder is None:
            self._warn(component, "voice_not_installed")
            return None
        try:
            config = read_voice_config(Path(folder))
        except FileNotFoundError:
            self._warn(component, "voice_files_missing")
            return None
        except ValueError:
            self._warn(component, "voice_config_invalid")
            return None
        if config.phoneme_type not in SUPPORTED_PHONEME_TYPES:
            self._warn(component, "unsupported_phoneme_type")
            return None
        return config

    def _voice(self, component: str) -> _Loaded | None:
        with self._lock:
            loaded = self._loaded.get(component)
            if loaded is not None:
                return loaded
            gate = self._gates.setdefault(component, threading.Lock())
        with gate:
            with self._lock:
                loaded = self._loaded.get(component)
            if loaded is not None:
                return loaded
            config = self._config(component)
            if config is None:
                return None
            signature = _signature(config.files.model)
            with self._lock:
                if component in self._failed and self._failed[component] == signature:
                    return None  # failed before with this very file; logged then
            try:
                _quiet_piper_log()
                voice = _piper().PiperVoice.load(
                    config.files.model, config_path=config.files.config, download_dir=config.files.model.parent
                )
                voice_config = getattr(voice, "config", None)
                loaded = _Loaded(
                    voice,
                    int(getattr(voice_config, "sample_rate", 0) or config.sample_rate),
                    max(1, int(getattr(voice_config, "num_speakers", 0) or config.speakers)),
                )
            except Exception as exc:  # noqa: BLE001 - a broken voice never stops the app
                with self._lock:
                    self._failed[component] = signature
                log.warning("piper: voice_load_failed (%s, %s)", component, type(exc).__name__)
                return None
            with self._lock:
                self._loaded[component] = loaded
                self._failed.pop(component, None)
            log.info("piper: voice loaded (%s)", component)
            return loaded

    def _warn(self, component: str, code: str, exc: BaseException | None = None) -> None:
        with self._lock:
            if (component, code) in self._warned:
                return
            self._warned.add((component, code))
        if exc is None:
            log.warning("piper: %s (%s)", code, component)
        else:
            log.warning("piper: %s (%s, %s)", code, component, type(exc).__name__)


def make_factory(
    store: ComponentStore, voice_ids: Callable[[], Iterable[str]] | Iterable[str] = ()
) -> Callable[[Mapping[str, Any]], PiperSynthesizer]:
    """The factory ``app`` registers: ``registry.register(DESCRIPTOR, make_factory(store, voice_ids))``.
    The descriptor has no settings; voices come from ``output.voices``."""
    return functools.partial(_create, store=store, voice_ids=voice_ids)


def _create(
    settings: Mapping[str, Any], *, store: ComponentStore, voice_ids: Callable[[], Iterable[str]] | Iterable[str]
) -> PiperSynthesizer:
    del settings
    return PiperSynthesizer(store, voice_ids)
