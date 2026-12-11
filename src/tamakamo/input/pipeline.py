# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio pipeline ``phrase_command_data`` (D12, D13, D29; section 6.5; ARC-14; CMD-10, CMD-24, CMD-25).

Wake phrase -> command from a closed list -> data in the command's data language. Ported from the
prototype's state machine onto the contracts; the constants are defaults tuned at stage 5.

- **Ring.** About 3 s of the ``speech`` signal; the command recogniser starts ``LOOKBACK_S`` before the
  trigger, so wake phrase, command and data may come in one breath.
- **Wake.** Any detector opens the command window, except during an open intake, ``REFRACTORY_S``
  after it, while ``speech.state.wake_masked`` is set (RUN-10) and during the listening pause.
- **Command.** The recogniser decides (never on a partial result); its phrase maps to a command
  through ``PhraseBook``. No command within the window ends the intake with an empty command id.
- **Data.** Hard evidence (``vad``) or weak evidence (``level``), the rules of section 6.5 "Data
  evidence"; the data wait counts from the command decision; the data length limit closes any
  recording (CMD-25). Data is recognised once, in the command's data language, off the audio thread
  with a timeout.
- **Did the user speak** (``speech_after_pause``): a separate VAD, reset per intake, gets audio from
  the moment the sound stopped plus 0.25 s, or everything after the trigger if nothing sounded.
- Every intake ends with exactly one ``Request``; ``input.state`` follows section 6.5 "Input states".
"""

import logging
import math
import threading
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tamakamo.contracts.common import RequestData
from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.events import InputState, RequestCancel, SpeechState
from tamakamo.contracts.input import (
    SAMPLE_RATE,
    AudioFrame,
    CommandRecognizer,
    CommandResult,
    DataRecognizer,
    PhraseEntry,
    PipelineAudio,
    Request,
    Vad,
    WakeDetector,
)
from tamakamo.input.ring import RingBuffer

log = logging.getLogger(__name__)

DESCRIPTOR = ProviderDescriptor(
    id="phrase_command_data",
    kind="audio_pipeline",
    api=1,
    title="Phrase → command → data",
    uses=("vad", "wake_detector", "command_recognizer", "data_recognizer"),
    capabilities=("wake_samples", "closed_command_list", "data_recording"),
    settings=(
        SettingSpec("data_max_seconds", "number", "Data length limit, seconds", default=30),
        SettingSpec(
            "command_guard",
            "group",
            "False-acceptance guard",
            advanced=True,
            settings=(
                SettingSpec("unk_copies", "number", default=4),
                SettingSpec("trap_words", "string", multiple=True, default=()),
                SettingSpec(
                    "confidence",
                    "group",
                    settings=(
                        SettingSpec("single_word", "number", default=0.95),
                        SettingSpec("other", "number", default=0.8),
                    ),
                ),
            ),
        ),
    ),
    requires_components=("vad", "wake_embedding", "wake_kws", "command_recognizer", "data_recognizer"),
)

RING_S = 3.0
LOOKBACK_S = 0.7
COMMAND_WINDOW_S = 4.0
COMMAND_SPEECH_EXTENSION_S = 2.0
REFRACTORY_S = 1.5
VAD_THRESHOLD = 0.5
DATA_WAIT_S = 4.0
END_SILENCE_S = 1.0
PAUSE_VAD_DELAY_S = 0.25
RECOGNITION_TIMEOUT_S = 60.0
# Data evidence (section 6.5; prototype constants, re-validated at stage 5)
DATA_CARRY_S = 0.8
DATA_MIN_SPEECH_S = 0.2
DATA_TAIL_S = 0.1
DATA_LEVEL_FACTOR = 1.5
DATA_MIN_VOICED_S = 0.09
DATA_ONSET_LAG_S = 0.15
FLOOR_WINDOW_S = 3.0
FLOOR_MIN_QUIET_S = 0.3
FLOOR_AFTER_MIN_S = 0.5
FLOOR_MIN = 0.003
ONSET_SILENCE_S = 0.5
ONSET_PREROLL_S = 0.7
SAMPLE_PREROLL_S = 0.5
"""A wake sample take starts this long before Record (the press and the first syllable may overlap)."""
SAMPLE_WAIT_S = 6.0
SAMPLE_END_SILENCE_S = 0.6
SAMPLE_CAPTURE_MAX_S = 5.0
CHECK_MERGE_S = 1.0
"""Control check: triggers closer than this count as one repetition."""
COMMAND_TEST_SILENCE_S = 1.0
"""Voice test of a command (CMD-4): the phrase ends after this much silence."""

_Block = tuple[int, int, bool, float]  # begin, end, VAD speech, level


def normalize(phrase: str) -> str:
    """Key of a phrase: lower case, single spaces; «ё» kept (the recogniser returns a phrase it was given)."""
    return " ".join(phrase.lower().split())


def _speech_zone(blocks: Sequence[_Block]) -> list[bool]:
    """Blocks counted as speech: those VAD declared and ``DATA_ONSET_LAG_S`` before them."""
    near = 0
    zone = [False] * len(blocks)
    for i in range(len(blocks) - 1, -1, -1):
        begin, end, speech, _ = blocks[i]
        if speech:
            near = int(DATA_ONSET_LAG_S * SAMPLE_RATE)
            zone[i] = True
        elif near > 0:
            zone[i] = True
            near -= end - begin
    return zone


def _quiet_level(blocks: Sequence[_Block], zone: Sequence[bool], min_s: float, since: int = 0) -> float | None:
    quiet = [(end - begin, rms) for (begin, end, _, rms), in_zone in zip(blocks, zone, strict=True)
             if not in_zone and begin >= since and math.isfinite(rms)]  # fmt: skip
    if sum(n for n, _ in quiet) < min_s * SAMPLE_RATE:
        return None
    return float(np.median([rms for _, rms in quiet]))


@dataclass
class Engines:
    """The engines a pipeline instance uses; ``pause_vad`` is a second VAD for ``speech_after_pause``."""

    vad: Vad
    pause_vad: Vad
    detectors: list[WakeDetector]
    recognizer: CommandRecognizer
    data: DataRecognizer | None


@dataclass
class _Job:
    """A service job of the audio loop while idle: a wake sample take or the control check (FRS-7)."""

    kind: str  # "sample", "speech" (the microphone check), "check" or "command"
    seconds: float = 0.0
    done: threading.Event = field(default_factory=threading.Event)
    start: int = -1
    audio: list[np.ndarray] = field(default_factory=list)
    heard: bool = False
    last_speech: int = 0
    end: int = 0
    triggers: int = 0
    last_hit: int = -(10**12)
    by_detector: dict[str, int] = field(default_factory=dict)
    take: np.ndarray | None = None
    reason: str | None = None
    result: CommandResult | None = None
    command_id: str | None = None
    recognizing: bool = False


@dataclass
class _Intake:
    request_id: str
    wake_position: int
    deadline: int
    pause_from: int
    speech_heard: bool = False
    entry: PhraseEntry | None = None
    result: CommandResult | None = None
    data: list[np.ndarray] = field(default_factory=list)
    data_start: int = 0
    decided: int = 0
    limit: int = 0
    floor: float = FLOOR_MIN


class PhraseCommandDataPipeline:
    """Contract ``AudioPipeline``. ``ctx`` is a ``PipelineContext`` plus ``command_language``,
    ``trap_words``, ``mic_state`` and ``engines`` (built by ``input``)."""

    def __init__(self, settings: Mapping[str, Any] | None = None, engines: Engines | None = None) -> None:
        settings = dict(settings or {})
        self._data_max_s = float(settings.get("data_max_seconds", 30))
        self._engines = engines
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._stop_reason: str | None = None
        self._cancel_reason: str | None = None
        self._reload = False
        self._masked = False
        self._speaking = False
        self._until: float | None = None
        self._state = "idle"
        self._intake: _Intake | None = None
        self._refractory_until = 0
        self._silent = int(ONSET_SILENCE_S * SAMPLE_RATE)
        self._history: deque[_Block] = deque()
        self._phrase_map: dict[str, PhraseEntry] = {}
        self._recognition: Future[Any] | None = None
        self._recognition_due = 0
        self._recognition_info: tuple[str, str, str] = ("", "", "")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="data-recognition")
        self._subscription: Any = None
        self.ring = RingBuffer(int(RING_S * SAMPLE_RATE))
        self.level_db: float | None = None
        self._raw_tail: deque[np.ndarray] = deque()
        self._raw_tail_size = 0
        self._job: _Job | None = None

    # --- contract AudioPipeline ---------------------------------------------------------------------

    def start(self, audio: PipelineAudio, ctx: Any, emit: Callable[[Request], None]) -> None:
        self._audio = audio
        self._ctx = ctx
        self._emit = emit
        if self._engines is None:
            self._engines = ctx.engines()
        self._apply_phrases()
        self._subscription = ctx.events.subscribe(
            "pipeline", {"speech.state": self._on_speech_state, "request.cancel": self._on_cancel}
        )
        self._running = True
        self._stop_reason = None
        self._thread = threading.Thread(target=self._loop, name="audio-core", daemon=True)
        self._thread.start()
        self._publish_state("idle")

    def stop(self, reason: str) -> None:
        with self._lock:
            self._stop_reason = reason
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(10)
        if self._subscription is not None:
            self._subscription.cancel()
            self._subscription = None

    def reload(self) -> None:
        with self._lock:
            self._reload = True

    def abort(self, reason: str) -> None:
        """End an open intake from outside (microphone break, sleep): ``aborted: reason``."""
        with self._lock:
            self._cancel_reason = reason

    @property
    def state(self) -> str:
        return self._state

    # --- service jobs: wake samples and the control check (FRS-7) ------------------------------------

    def record_take(self, timeout_s: float) -> tuple[np.ndarray | None, str | None]:
        """Raw microphone from just before the call until the phrase ends; blocks. (take, refusal)."""
        job = _Job("sample")
        return self._run_job(job, timeout_s, lambda: (job.take, job.reason))

    def record_speech(self, timeout_s: float) -> tuple[np.ndarray | None, str | None]:
        """The microphone check (FRS-3): like a sample take, but long speech ends the take at the capture
        limit instead of refusing it. (take, refusal)."""
        job = _Job("speech")
        return self._run_job(job, timeout_s, lambda: (job.take, job.reason))

    def count_triggers(self, seconds: float) -> tuple[int, dict[str, int], str | None]:
        """Distinct wake triggers within ``seconds``; no intake opens meanwhile. Blocks."""
        job = _Job("check", seconds=float(seconds))
        return self._run_job(job, seconds + 5.0, lambda: (job.triggers, dict(job.by_detector), job.reason))

    def test_command(self, timeout_s: float) -> tuple[CommandResult | None, str | None, str | None]:
        """CMD-4: the command recogniser hears one phrase, without the wake phrase; nothing runs.
        (result, command id of the phrase, refusal)."""
        job = _Job("command")
        return self._run_job(job, timeout_s, lambda: (job.result, job.command_id, job.reason))

    def _run_job(self, job: _Job, timeout_s: float, result: Callable[[], Any]) -> Any:
        with self._lock:
            if not self._running or self._stop_reason is not None:
                job.reason = "not_listening"
            elif self._job is not None or self._state != "idle" or self._speaking:
                job.reason = "busy"
            else:
                self._job = job
        if job.reason is None and not job.done.wait(timeout_s):
            with self._lock:
                if self._job is job:
                    self._job = None
            job.reason = job.reason or "timeout"
        return result()

    def _step_command_test(self, job: _Job, frame: AudioFrame, speech: bool, end: int) -> None:
        recognizer = self._engines.recognizer  # type: ignore[union-attr]
        if not job.recognizing:
            recognizer.start(frame.position)
            job.recognizing = True
        result = recognizer.feed(frame.speech)
        if speech:
            job.heard = True
            job.last_speech = end
        waited = (end - job.start) / SAMPLE_RATE
        done = result is not None
        if not done and job.heard and (end - job.last_speech) / SAMPLE_RATE >= COMMAND_TEST_SILENCE_S:
            done = True
        if not done and waited >= (SAMPLE_WAIT_S + SAMPLE_CAPTURE_MAX_S if job.heard else SAMPLE_WAIT_S):
            done = True
        if not done:
            return
        if result is None:
            result = recognizer.finish()
        job.result = result
        entry = self._entry_for(result) if result is not None and result.phrase else None
        job.command_id = entry.command_id if entry is not None else None
        self._end_job(job, None if job.heard else "no_speech")

    def _end_job(self, job: _Job, reason: str | None = None) -> None:
        with self._lock:
            if self._job is job:
                self._job = None
        if reason is not None and job.reason is None:
            job.reason = reason
        for detector in self._engines.detectors if self._engines else []:
            reset = getattr(detector, "reset", None)
            if reset is not None:
                reset()  # the phrase just spoken must not trigger afterwards
        self._refractory_until = self.ring.end + int(REFRACTORY_S * SAMPLE_RATE)
        job.done.set()

    def _step_job(self, job: _Job, frame: AudioFrame, speech: bool, end: int) -> None:
        if job.start < 0:
            job.start = frame.position
            job.end = frame.position + int(job.seconds * SAMPLE_RATE)
            if job.kind in ("sample", "speech"):
                job.audio = list(self._raw_tail)
        if job.kind == "command":
            self._step_command_test(job, frame, speech, end)
            return
        if job.kind == "check":
            for detector in self._engines.detectors:  # type: ignore[union-attr]
                hit = detector.feed(frame.detect, frame.position)
                if hit is None:
                    continue
                name = getattr(detector, "name", type(detector).__name__)
                job.by_detector[name] = job.by_detector.get(name, 0) + 1
                if hit.position - job.last_hit >= CHECK_MERGE_S * SAMPLE_RATE:
                    job.triggers += 1
                    job.last_hit = hit.position
            if end >= job.end:
                self._end_job(job)
            return
        job.audio.append(frame.raw.copy())
        if speech:
            job.heard = True
            job.last_speech = end
        waited = (end - job.start) / SAMPLE_RATE
        if not job.heard:
            if waited >= SAMPLE_WAIT_S:
                self._end_job(job, "no_speech")
            return
        if (end - job.last_speech) / SAMPLE_RATE < SAMPLE_END_SILENCE_S:
            if waited >= SAMPLE_WAIT_S + SAMPLE_CAPTURE_MAX_S:
                if job.kind == "speech":
                    job.take = np.concatenate(job.audio)
                    self._end_job(job)
                else:
                    self._end_job(job, "too_long")
            return
        job.take = np.concatenate(job.audio) if job.audio else np.zeros(0, np.float32)
        self._end_job(job)

    # --- events -------------------------------------------------------------------------------------

    def _on_speech_state(self, event: SpeechState) -> None:
        with self._lock:
            self._masked = event.wake_masked
            if self._speaking and not event.speaking:
                self._until = event.until
            self._speaking = event.speaking

    def _on_cancel(self, event: RequestCancel) -> None:
        if event.by in ("key", "ui", "exit"):
            with self._lock:
                self._cancel_reason = "exit" if event.by == "exit" else "cancel"

    # --- the audio core thread ----------------------------------------------------------------------

    def _loop(self) -> None:
        while True:
            with self._lock:
                stop = self._stop_reason
                cancel, self._cancel_reason = self._cancel_reason, None
            if cancel and self._intake is not None:
                self._abort(cancel)
            if stop is not None:
                if self._intake is not None:
                    self._abort(stop)
                job = self._job
                if job is not None:
                    self._end_job(job, "not_listening")
                self._running = False
                return
            try:
                frame = self._audio.read(0.1)
            except Exception:  # noqa: BLE001 - an audio error ends an intake, never the loop
                log.exception("audio read failed")
                if self._intake is not None:
                    self._abort("error")
                continue
            if frame is None:
                if self._state == "processing":
                    self._check_recognition()
                continue
            try:
                self._process(frame)
            except Exception:  # noqa: BLE001 - an exception inside an intake: aborted: error
                log.exception("pipeline step failed")
                if self._intake is not None:
                    self._abort("error")

    def _process(self, frame: AudioFrame) -> None:
        engines = self._engines
        assert engines is not None
        detect, speech_sig = frame.detect, frame.speech
        end = frame.position + speech_sig.size
        self.ring.skip_to(frame.position)
        self.ring.write(speech_sig)
        raw = frame.raw
        if raw.size:
            rms = float(np.sqrt(np.mean(np.square(raw), dtype=np.float64)))
            self.level_db = 20 * math.log10(max(rms, 1e-6))
            self._raw_tail.append(raw.copy())
            self._raw_tail_size += raw.size
            while self._raw_tail and self._raw_tail_size - self._raw_tail[0].size >= SAMPLE_PREROLL_S * SAMPLE_RATE:
                self._raw_tail_size -= self._raw_tail.popleft().size
        speech = engines.vad.speech_prob(detect) >= VAD_THRESHOLD
        self._history.append((frame.position, end, speech, float(np.std(detect))))
        horizon = end - int((max(self._data_max_s, RING_S) + 10) * SAMPLE_RATE)
        while self._history and self._history[0][1] <= horizon:
            self._history.popleft()
        if speech:
            if self._silent >= ONSET_SILENCE_S * SAMPLE_RATE:
                self._speech_onset(frame.position)
            self._silent = 0
        else:
            self._silent += speech_sig.size

        intake = self._intake
        if intake is not None and self._state in ("command_window", "recording") and end > intake.pause_from:
            begin = max(frame.position, intake.pause_from) - frame.position
            if begin < detect.size and engines.pause_vad.speech_prob(detect[begin:]) >= VAD_THRESHOLD:
                intake.speech_heard = True

        if self._state == "idle":
            with self._lock:
                reload, self._reload = self._reload, False
            if reload:
                self._apply_phrases()
            job = self._job
            if job is not None:
                self._step_job(job, frame, speech, end)
            else:
                self._step_detectors(detect, frame.position)
        elif self._state == "command_window":
            self._step_command(speech_sig, end, speech)
        elif self._state == "recording":
            self._step_data(speech_sig, end, speech)
        elif self._state == "processing":
            self._check_recognition()

    def _speech_onset(self, position: int) -> None:
        preroll = self.ring.read(position - int(ONSET_PREROLL_S * SAMPLE_RATE), position)
        for detector in self._engines.detectors:  # type: ignore[union-attr]
            handler = getattr(detector, "on_speech_onset", None)
            if handler is not None:
                handler(preroll, position)

    # --- wake ---------------------------------------------------------------------------------------

    def _step_detectors(self, detect: np.ndarray, position: int) -> None:
        found = None
        for detector in self._engines.detectors:  # type: ignore[union-attr]
            hit = detector.feed(detect, position)
            if hit is not None and found is None:
                found = hit
        if found is None:
            return
        with self._lock:
            masked = self._masked
        if masked or position < self._refractory_until:
            log.info("wake ignored (%s)", "masked" if masked else "refractory")
            return
        self._wake(found.phrase_end if found.phrase_end is not None else found.position)

    def _wake(self, anchor: int) -> None:
        engines = self._engines
        assert engines is not None
        end = self.ring.end
        window_start = max(self.ring.start, anchor - int(LOOKBACK_S * SAMPLE_RATE))
        with self._lock:
            speaking, until = self._speaking, self._until
        pause_from = anchor
        if speaking or until is not None:
            stopped = self._audio.position_at(until) if until is not None else end
            pause_from = max(anchor, stopped + int(PAUSE_VAD_DELAY_S * SAMPLE_RATE))
        self._intake = _Intake(
            request_id=uuid.uuid4().hex[:12],
            wake_position=anchor,
            deadline=anchor + int(COMMAND_WINDOW_S * SAMPLE_RATE),
            pause_from=pause_from,
        )
        engines.pause_vad.reset()
        self._state = "command_window"
        self._publish_state("command_window")
        log.info("wake at %.2f s", anchor / SAMPLE_RATE)
        engines.recognizer.start(window_start)
        backlog = self.ring.read(window_start, end)
        for offset in range(0, backlog.size, 512):
            result = engines.recognizer.feed(backlog[offset : offset + 512])
            if result is not None:
                self._decide(result, end)
                return

    # --- command ------------------------------------------------------------------------------------

    def _step_command(self, speech_sig: np.ndarray, end: int, speech: bool) -> None:
        intake = self._intake
        engines = self._engines
        assert intake is not None and engines is not None
        result = engines.recognizer.feed(speech_sig)
        if result is not None:
            self._decide(result, end)
            return
        limit = intake.deadline + (int(COMMAND_SPEECH_EXTENSION_S * SAMPLE_RATE) if speech else 0)
        if end < limit:
            return
        result = engines.recognizer.finish()
        if result is not None and self._entry_for(result) is not None:
            self._decide(result, end)
            return
        log.info("no command in the window")
        self._finish(command_id=None, data=None)

    def _entry_for(self, result: CommandResult) -> PhraseEntry | None:
        if result.phrase is None:
            return None
        return self._phrase_map.get(normalize(result.phrase))

    def _decide(self, result: CommandResult, end: int) -> None:
        intake = self._intake
        assert intake is not None
        entry = self._entry_for(result)
        if entry is None:
            self._engines.recognizer.start(end)  # type: ignore[union-attr]
            return  # not a phrase of an enabled command: keep listening until the window ends
        intake.entry = entry
        intake.result = result
        log.info("command %s decided, confidence %.2f", entry.command_id, result.confidence)
        if entry.data_mode == "none":
            self._close_capture(entry)
            self._finish(command_id=entry.command_id, data=None)
            return
        intake.decided = end
        intake.data_start = max(self.ring.start, result.end if result.end is not None else end)
        intake.data = [self.ring.read(intake.data_start, end)]
        intake.floor = self._noise_floor(end)
        limit_s = entry.data_max_seconds if entry.data_max_seconds is not None else self._data_max_s
        intake.limit = end + int(limit_s * SAMPLE_RATE)
        self._state = "recording"
        self._publish_state("recording")

    # --- data ---------------------------------------------------------------------------------------

    def _noise_floor(self, end: int) -> float:
        begin = end - int(FLOOR_WINDOW_S * SAMPLE_RATE)
        window = [b for b in self._history if begin <= b[0] and b[1] <= end]
        level = _quiet_level(window, _speech_zone(window), FLOOR_MIN_QUIET_S)
        if level is None:
            loudness = [b[3] for b in window if math.isfinite(b[3])]
            return max(FLOOR_MIN, float(np.percentile(loudness, 10))) if loudness else FLOOR_MIN
        return max(FLOOR_MIN, level)

    def _evidence(self, start: int, floor_before: float) -> tuple[bool, bool, int]:
        """(hard evidence, weak evidence, end of the last such speech); section 6.5 "Data evidence"."""
        blocks = [b for b in self._history if b[1] > start]
        zone = _speech_zone(blocks)
        after = _quiet_level(blocks, zone, FLOOR_AFTER_MIN_S, since=start)
        floor = floor_before if after is None else max(FLOOR_MIN, after)
        loud = DATA_LEVEL_FACTOR * floor
        tail_end = start + int(DATA_TAIL_S * SAMPLE_RATE)
        total, last = 0, start
        carried, carried_last, carried_loud = True, start, start
        voiced = 0
        for (begin, end, speech, rms), nearby in zip(blocks, zone, strict=True):
            if not speech:
                carried = False
            elif carried:
                carried_last = end
                if rms > loud:
                    carried_loud = end
            else:
                total += end - begin
                last = end
            if nearby and end > tail_end and rms > loud:
                voiced += end - max(begin, tail_end)
        firm = total >= DATA_MIN_SPEECH_S * SAMPLE_RATE or carried_loud > start + int(DATA_CARRY_S * SAMPLE_RATE)
        soft = voiced >= DATA_MIN_VOICED_S * SAMPLE_RATE
        if firm or soft:
            last = max(last, carried_last)
        return firm, soft, last

    def _step_data(self, speech_sig: np.ndarray, end: int, speech: bool) -> None:
        intake = self._intake
        assert intake is not None and intake.entry is not None
        intake.data.append(speech_sig.copy())
        firm, soft, last_speech = self._evidence(intake.data_start, intake.floor)
        evidence = "vad" if firm else "level" if soft else None
        quiet = not speech and end - last_speech >= END_SILENCE_S * SAMPLE_RATE
        if firm and quiet:
            self._end_data(evidence, "silence")
        elif end >= intake.limit:
            log.info("data recording closed by the data length limit")
            self._end_data(evidence, "limit")
        elif not firm and not speech and end - intake.decided >= DATA_WAIT_S * SAMPLE_RATE:
            if not soft:
                self._end_data(None, "wait")
            elif quiet:
                self._end_data(evidence, "wait")

    def _end_data(self, evidence: str | None, reason: str) -> None:
        intake = self._intake
        assert intake is not None and intake.entry is not None
        entry = intake.entry
        self._close_capture(entry)
        if evidence is None:
            self._finish(command_id=entry.command_id, data=None)
            return
        audio = np.concatenate(intake.data)
        language = entry.data_language or "en"
        recognizer = self._engines.data  # type: ignore[union-attr]
        if recognizer is None:
            self._finish(entry.command_id, RequestData("", language, evidence, "recognition_failed"))  # type: ignore[arg-type]
            return
        # Recognised on its own thread; the audio core keeps reading and polls the result.
        future = self._executor.submit(recognizer.transcribe, audio, language)
        self._recognition = future
        self._recognition_due = self.ring.end + int(RECOGNITION_TIMEOUT_S * SAMPLE_RATE)
        self._recognition_info = (entry.command_id, language, evidence)

    def _check_recognition(self) -> None:
        future = self._recognition
        if future is None or self._intake is None:
            return
        command_id, language, evidence = self._recognition_info
        if not future.done():
            if self.ring.end < self._recognition_due:
                return
            future.cancel()
            log.warning("data recognition timed out")
            self._recognition = None
            self._finish(command_id, RequestData("", language, evidence, "recognition_failed"))  # type: ignore[arg-type]
            return
        self._recognition = None
        try:
            transcript = future.result()
        except Exception as exc:  # noqa: BLE001 - recogniser failure: recognition_failed
            log.warning("data recognition failed (%s)", type(exc).__name__)
            self._finish(command_id, RequestData("", language, evidence, "recognition_failed"))  # type: ignore[arg-type]
            return
        text = " ".join(transcript.text.split())
        if not text and evidence == "level":
            self._finish(command_id, None)  # weak evidence and nothing recognised: no data
            return
        self._finish(command_id, RequestData(text, language, evidence))  # type: ignore[arg-type]

    # --- ending an intake ---------------------------------------------------------------------------

    def _close_capture(self, entry: PhraseEntry) -> None:
        self._state = "processing"
        self._publish_state("processing", intake_cue=entry.intake_cue)

    def _finish(self, command_id: str | None, data: RequestData | None, aborted: str | None = None) -> None:
        intake = self._intake
        assert intake is not None
        self._intake = None
        self._emit(
            Request(
                request_id=intake.request_id,
                source="voice",
                command_id=command_id,
                data=data,
                aborted=aborted,  # type: ignore[arg-type]
                speech_after_pause=intake.speech_heard,
            )
        )
        self._refractory_until = self.ring.end + int(REFRACTORY_S * SAMPLE_RATE)
        for detector in self._engines.detectors:  # type: ignore[union-attr]
            detector.reset()
        self._state = "idle"
        self._publish_state("idle", paused=aborted == "pause")

    def _abort(self, reason: str) -> None:
        log.info("intake aborted: %s", reason)
        if self._recognition is not None:
            self._recognition.cancel()
            self._recognition = None
        self._finish(command_id=None, data=None, aborted=reason)

    def _publish_state(self, state: str, intake_cue: bool | None = None, paused: bool = False) -> None:
        intake = self._intake
        mic = self._ctx.mic_state() if hasattr(self._ctx, "mic_state") else "ok"
        self._ctx.events.publish(
            InputState(state, mic, paused, intake.request_id if intake else None, intake_cue)  # type: ignore[arg-type]
        )

    # --- phrases ------------------------------------------------------------------------------------

    def _apply_phrases(self) -> None:
        engines = self._engines
        assert engines is not None
        entries = self._ctx.phrases.entries(self._ctx.command_language)
        self._phrase_map = {normalize(p): e for e in entries for p in e.phrases}
        trap = list(self._ctx.trap_words) if hasattr(self._ctx, "trap_words") else []
        engines.recognizer.set_phrases(sorted(self._phrase_map), trap)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
