# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Input contracts: audio pipeline, engines, audio source, echo canceller (architecture 5.2, D11 ... D14).

Audio everywhere: mono ``float32`` samples in [-1, 1] at 16 kHz (``SAMPLE_RATE``). A position is the
index of a sample on the microphone sample axis, counted from the opening of the audio source; all
signals of an ``AudioFrame`` share positions.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np

from tamakamo.contracts.common import AbortReason, DataMode, DeviceStatus, RequestData, RequestSource
from tamakamo.contracts.components import ComponentStore
from tamakamo.contracts.core import EventBus, ProviderRegistry
from tamakamo.contracts.llm import LlmService

SAMPLE_RATE: Final = 16000


# --- requests and phrases -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Request:
    """What an input source yields at the end of an intake; ``input`` publishes it as ``request.received``."""

    request_id: str
    source: RequestSource
    command_id: str | None
    data: RequestData | None
    aborted: AbortReason | None = None
    speech_after_pause: bool = False


@dataclass(frozen=True, slots=True)
class PhraseEntry:
    """One enabled command with phrases in a command language, not-ready ones included (CMD-7).

    ``data_language``: ``@primary`` already resolved; None with ``data_mode`` ``none``.
    ``data_max_seconds`` None: the pipeline setting ``data_max_seconds`` applies (CMD-25).
    ``intake_cue`` False for a ``stops_all`` command.
    """

    command_id: str
    phrases: tuple[str, ...]
    data_language: str | None
    data_mode: DataMode
    data_max_seconds: float | None = None
    intake_cue: bool = True


class PhraseBook(Protocol):
    """commands -> input."""

    @property
    def version(self) -> int:
        """Phrase set version, as in ``commands.changed``."""
        ...

    def entries(self, language: str) -> list[PhraseEntry]: ...


@dataclass(frozen=True, slots=True)
class PhraseIssue:
    """Words of a phrase missing from the command recogniser's vocabulary (CMD-3)."""

    phrase: str
    unknown_words: tuple[str, ...]


class PhraseChecker(Protocol):
    """input -> commands, ui; for pipelines with ``closed_command_list``. Keeps the letter «ё»."""

    def check(self, language: str, phrases: list[str]) -> list[PhraseIssue]: ...


# --- audio ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class AudioBlock:
    """Raw microphone samples. ``device_time``: session time of the first sample; unused in v1."""

    samples: np.ndarray
    device_time: float | None = None


class AudioSource(Protocol):
    """Provider kind ``audio_source``: the raw microphone (``wasapi``) or a recording (``file``)."""

    device: str
    """Full endpoint name; keys the device pair in ``echo.json``."""

    breaks: int
    """Grows on every gap, overflow and reopen."""

    def read(self, timeout: float) -> AudioBlock | None: ...

    def now(self) -> int:
        """Samples captured so far, including the time since the last block."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class AudioFrame:
    """Signals after ``EchoStage``, all at the same positions.

    ``detect`` feeds wake detectors and VAD; ``speech`` the command and data recognisers;
    ``raw`` is the raw microphone (level, samples, diagnostics).
    """

    position: int
    detect: np.ndarray
    speech: np.ndarray
    raw: np.ndarray


class PipelineAudio(Protocol):
    """input (audio source + EchoStage) -> pipeline."""

    lag: int
    """Delay in samples added by the echo canceller; 0 without it. Shifts only delivery time."""

    def read(self, timeout: float) -> AudioFrame | None: ...

    def position_at(self, t: float) -> int:
        """Microphone position at session time ``t``."""
        ...


class EchoCanceller(Protocol):
    """Provider kind ``echo_canceller`` (``speex``, ``none``; RUN-11, D11)."""

    frame: int
    """Samples per frame (speex: 160 = 10 ms)."""

    lag: int
    """One delay for both outputs."""

    def process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One frame of microphone and reference; returns ``(detect, speech)``. A canceller without a
        split returns one signal twice. Called only from the audio core thread."""
        ...

    def reset(self) -> None:
        """Called only from the audio core thread."""
        ...


# --- engines used by pipelines --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Detection:
    """A wake phrase detection. ``phrase_end``: position where the phrase ended, if known."""

    detector: str
    position: int
    score: float
    phrase_end: int | None = None
    sample: str | None = None


class WakeDetector(Protocol):
    """Provider kind ``wake_detector`` (``dtw``, ``sherpa_kws``)."""

    name: str

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        """``position``: index of the frame's first sample."""
        ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class CommandResult:
    """A command recogniser decision. ``phrase`` None: no phrase of the grammar.

    ``end``: position where the last word ended, if known.
    """

    phrase: str | None
    heard: str
    confidence: float
    end: int | None = None


class CommandRecognizer(Protocol):
    """Provider kind ``command_recognizer`` (``vosk``, D13)."""

    def set_phrases(self, phrases: list[str], trap_words: list[str]) -> None:
        """Rebuild the grammar ([unk] copies, trap words, CMD-24); the model stays loaded."""
        ...

    def unknown_words(self, words: list[str]) -> list[str]: ...

    def start(self, position: int) -> None:
        """New command window."""
        ...

    def feed(self, frame: np.ndarray) -> CommandResult | None:
        """Final result at an endpoint, else None."""
        ...

    def partial(self) -> str:
        """Partial text; never a decision (section 6.5)."""
        ...

    def finish(self) -> CommandResult | None:
        """Take the final result; the window closes."""
        ...


class Vad(Protocol):
    """Provider kind ``vad`` (``silero``)."""

    def speech_prob(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None:
        """A fresh VAD per intake (section 6.10)."""
        ...


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    language: str


class DataRecognizer(Protocol):
    """Provider kind ``data_recognizer`` (``faster_whisper``, D14). One pass, language set explicitly."""

    languages: frozenset[str]

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript: ...


# --- pipeline -------------------------------------------------------------------------------------


class PipelineContext(Protocol):
    """Contract ports a pipeline gets; ``llm`` only if its descriptor declares that it needs the LLM."""

    phrases: PhraseBook
    components: ComponentStore
    providers: ProviderRegistry
    """Creates the engine kinds listed in the descriptor's ``uses``."""
    events: EventBus
    """The pipeline reads ``speech.state`` and ``request.cancel`` and publishes ``input.state``."""
    llm: LlmService | None


class AudioPipeline(Protocol):
    """Provider kind ``audio_pipeline`` (ARC-14, D12). One intake at a time."""

    def start(self, audio: PipelineAudio, ctx: PipelineContext, emit: Callable[[Request], None]) -> None: ...

    def stop(self, reason: AbortReason) -> None:
        """``pause``, ``mic`` or ``exit``; ends an open intake with that ``aborted`` reason."""
        ...

    def reload(self) -> None:
        """Phrases or command language changed; applied after an open intake."""
        ...


class InputSource(Protocol):
    """Provider kind ``input_source`` (``voice``, ``text``; ARC-9). Yields the same ``Request``."""

    def start(self, emit: Callable[[Request], None]) -> None: ...

    def stop(self, reason: AbortReason) -> None: ...


# --- admin ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WakeSample:
    """A recorded wake phrase sample (FRS-7). ``id`` is the file stem; ``created`` ISO 8601 local."""

    id: str
    created: str
    seconds: float


@dataclass(frozen=True, slots=True)
class SampleTake:
    """The result of one Record press. ``reason`` when refused: ``busy`` (an intake is open or the app
    speaks), ``not_listening``, ``no_speech``, ``too_short``, ``too_long``, ``too_quiet``, ``too_loud``,
    ``timeout``."""

    sample: WakeSample | None
    reason: str | None = None
    speech_s: float = 0.0
    level_db: float | None = None


@dataclass(frozen=True, slots=True)
class MicCheck:
    """The "say something" check of the Audio page and the wizard's audio step (FRS-3), on the raw
    microphone: the VAD heard speech and its level is neither too low nor too high. ``reason`` is None
    when it passed, else ``busy``, ``not_listening``, ``no_speech``, ``too_quiet``, ``too_loud`` or
    ``timeout``. ``level_db`` is the speech RMS and ``peak_db`` its peak, both dBFS."""

    reason: str | None
    speech_s: float = 0.0
    level_db: float | None = None
    peak_db: float | None = None


@dataclass(frozen=True, slots=True)
class WakeCheck:
    """Control check (FRS-7): distinct triggers in the window and per detector; it never blocks."""

    seconds: float
    triggers: int
    by_detector: Mapping[str, int]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class CommandTest:
    """Voice test of the command phrases (CMD-4): what the recogniser heard and which command's phrase
    it took, with the confidence; nothing runs. ``reason``: ``busy``, ``not_listening``, ``no_speech``,
    ``timeout``."""

    command_id: str | None
    phrase: str | None
    heard: str
    confidence: float
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class EchoStatus:
    """Echo canceller on the Audio page (D11): ``setting`` speex or none; ``active`` it subtracts now;
    ``failed`` the library is missing or failed; ``delay_ms`` the canceller's delay."""

    setting: str
    active: bool
    failed: bool
    delay_ms: float


class InputAdmin(Protocol):
    """input -> ui, app: listening pause, devices, level, wake samples and check, echo canceller state."""

    def set_paused(self, paused: bool) -> None:
        """Listening pause (RUN-2)."""
        ...

    @property
    def paused(self) -> bool:
        """The listening pause is on (the main screen's pause and resume control)."""
        ...

    def device(self) -> DeviceStatus:
        """The microphone in use (section 6.12)."""
        ...

    def level(self) -> float | None:
        """Raw-microphone level of the latest ~100 ms in dBFS; None while paused, lost or busy."""
        ...

    def samples(self) -> list[WakeSample]: ...

    def record_sample(self, timeout_s: float = 15.0) -> SampleTake:
        """Blocks while the user says the phrase once (FRS-7); the sample is saved and loaded at once."""
        ...

    def delete_sample(self, sample_id: str) -> bool: ...

    def delete_samples(self) -> int:
        """All samples, one button (SEC-7)."""
        ...

    def check_wake(self, seconds: float) -> WakeCheck:
        """Blocks for ``seconds`` counting triggers; no intake opens meanwhile."""
        ...

    def echo_status(self) -> EchoStatus: ...

    def check_microphone(self, timeout_s: float = 15.0) -> MicCheck:
        """Blocks while the user says something (FRS-3); nothing is kept and no intake opens."""
        ...

    def test_command(self, timeout_s: float = 15.0) -> CommandTest:
        """Blocks while the user says one command phrase, without the wake phrase (CMD-4)."""
        ...
