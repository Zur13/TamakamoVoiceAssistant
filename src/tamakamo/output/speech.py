# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech sink (output sink ``speech``; D18, D24; sections 4.6, 6.4 step 5, 6.10, 6.15; RUN-3, RUN-4, RUN-10).

One worker thread synthesises and plays, in this order of priority:

1. cues (``listening``, ``intake_closed``), even during the output pause;
2. during the pause only the response of the open intake;
3. otherwise responses in arrival order, so an intake response sounds before the answer resumes;
4. the current answer, part by part, each part cleaned for speech (section 6.15);
5. deferred script errors, once no answer is unfinished and no intake is open.

The output pause (``input.state {command_window}``) stops the sound at once; ``output.resume`` restarts
the interrupted sentence from its start, or with ``rewind`` the named answer from its first sentence.
A replaced answer's unplayed sound and its pending error response are dropped (deferred errors stay);
``request.cancel`` drops everything and discards deferred errors.

``speech.done`` follows ``result.done``/``result.error`` once nothing of the request is left to speak and
output is not paused; every request that closes gets one, also without any speech.
"""

import logging
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from tamakamo.contracts.common import Clock, DeviceStatus
from tamakamo.contracts.core import EventBus, ResponseCatalog
from tamakamo.contracts.events import (
    InputState,
    OutputResume,
    RequestCancel,
    RequestFinished,
    RequestReplaced,
    RequestStageChanged,
    ResultDone,
    ResultError,
    ResultSay,
    SpeechDone,
    SpeechEnd,
    SpeechStart,
    SpeechState,
)
from tamakamo.contracts.output import Synthesizer
from tamakamo.output.cleaner import Note, Speak, SpeechTextCleaner, clean_text
from tamakamo.output.cues import RATE as CUE_RATE
from tamakamo.output.cues import cue_sound

log = logging.getLogger(__name__)

VOICE_SAMPLES = Path(__file__).with_name("voice_samples.yaml")


def voice_sample(language: str) -> str | None:
    """The sample sentence for ``language`` from ``voice_samples.yaml``, None if it has none."""
    from tamakamo.core.files import FileError, load_yaml_file

    try:
        samples = (load_yaml_file(VOICE_SAMPLES).data or {}).get("samples") or {}
    except (FileError, OSError):
        return None
    text = samples.get(language)
    return text if isinstance(text, str) and text.strip() else None

OWN_NAME = ("tamakamo", "тамакамо")
MASK_TAIL_S = 0.6
MAX_FAILURES = 3
OWN_CUES = {"not_recognized": "not_recognized", "stopped": "stopped"}


class Player(Protocol):
    """The app's one player (D31); the real one plays on the output device and feeds the playback
    reference. ``play`` blocks until the sound ended or ``stop`` was called."""

    def play(self, samples: np.ndarray, rate: int, on_start: Callable[[], None]) -> bool:
        """True if played to the end, False if stopped."""
        ...

    def stop(self) -> None: ...

    def device(self) -> DeviceStatus: ...


@dataclass
class _Item:
    sentence_id: int
    text: str  # cleaned; for a note the response code
    language: str | None
    note: bool = False
    masked: bool = False


@dataclass
class _Answer:
    request_id: str
    speak: bool = False  # only request.stage {working, speak: true} makes an answer unfinished
    items: list[_Item] = field(default_factory=list)
    pos: int = 0
    closed: bool = False
    dropped: bool = False
    finished: bool = False
    synthesis_reported: bool = False
    playback_reported: bool = False
    done_published: bool = False
    cleaner: SpeechTextCleaner = field(default_factory=SpeechTextCleaner)
    pauses: dict[int, int] = field(default_factory=dict)  # sentence_id -> pauses without a command
    last_sentence: int = 0
    failures: int = 0  # consecutive plays that failed without a cut (a lost device): skip after MAX_FAILURES


@dataclass
class _Response:
    request_id: str
    code: str
    deferred: bool = False
    language: str | None = None  # a preview in this language; None: the primary output language
    text: str | None = None  # a voice preview: this text ...
    voice: str | None = None  # ... with this voice


@dataclass
class _Cue:
    name: str
    setting: str  # the cues.<setting> key; "preview" for a page's preview
    samples: np.ndarray | None = None  # a preview of other audio (a wake sample) instead of a cue
    rate: int = 0


Playing = Literal["answer", "response", "cue"]


class SpeechSink:
    """Contract ``OutputSink`` (name ``speech``) driven by bus events; also ``OutputAdmin.device``."""

    name = "speech"

    def __init__(
        self,
        bus: EventBus,
        synthesizer: Synthesizer,
        player: Player,
        responses: ResponseCatalog,
        clock: Clock,
        *,
        voice_for: Callable[[str], str | None],
        primary_output: Callable[[], str] = lambda: "en",
        cue_setting: Callable[[str], tuple[bool, str]] = lambda name: (True, ""),
        cue_volume: Callable[[], float] = lambda: 0.5,
        user_sounds: Path | None = None,
        wake_phrase: Callable[[], str] = lambda: "Hey Tamakamo",
    ) -> None:
        self._bus = bus
        self._synth = synthesizer
        self._player = player
        self._responses = responses
        self._clock = clock
        self._voice_for = voice_for
        self._primary = primary_output
        self._cue_setting = cue_setting
        self._cue_volume = cue_volume
        self._user_sounds = user_sounds
        self._wake_phrase = wake_phrase
        self._cond = threading.Condition()
        self._answers: dict[str, _Answer] = {}
        self._order: list[str] = []  # answers in arrival order
        self._responses_q: deque[_Response] = deque()
        self._cues: deque[_Cue] = deque()
        self._paused = False
        self._intake: str | None = None  # request id of the open intake
        self._playing: tuple[Playing, str | None, int] | None = None  # kind, request id, item index
        self._cut: bool = False  # the current sound was stopped by pause/replace/cancel
        self._since_pause_event = False  # replaced/cancel since the pause (RUN-10 counting)
        self._speaking = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="speech", daemon=True)
        self._subscription = None

    def start(self) -> None:
        self._subscription = self._bus.subscribe(
            "output",
            {
                "result.say": self._on_say,
                "result.done": self._on_closed,
                "result.error": self._on_closed,
                "request.stage": self._on_stage,
                "request.replaced": self._on_replaced,
                "request.cancel": self._on_cancel,
                "request.finished": self._on_finished,
                "output.resume": self._on_resume,
                "input.state": self._on_input_state,
            },
        )
        self._thread.start()

    def close(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._player.stop()
        self._thread.join(5)

    def device(self) -> DeviceStatus:
        return self._player.device()

    # --- OutputSink (direct calls; the bus handlers use the same logic) -----------------------------

    def handle(self, event: ResultSay | ResultDone | ResultError) -> None:
        if isinstance(event, ResultSay):
            self._on_say(event)
        else:
            self._on_closed(event)

    def hold(self) -> None:
        self._pause()

    def resume(self, rewind: str | None) -> None:
        self._on_resume(OutputResume("", rewind))

    def cancel(self, request_id: str | None) -> None:
        self._on_cancel(RequestCancel("ui", request_id))

    # --- event handlers -----------------------------------------------------------------------------

    def _answer(self, request_id: str) -> _Answer:
        answer = self._answers.get(request_id)
        if answer is None:
            answer = _Answer(request_id)
            self._answers[request_id] = answer
            self._order.append(request_id)
        return answer

    def _on_stage(self, event: RequestStageChanged) -> None:
        if event.stage == "working":
            with self._cond:
                self._answer(event.request_id).speak = bool(event.speak)

    def _on_say(self, event: ResultSay) -> None:
        with self._cond:
            if event.standard is not None:
                answer = self._answers.get(event.request_id)
                if answer is not None and answer.dropped and not event.deferred:
                    return
                self._responses_q.append(_Response(event.request_id, event.standard, event.deferred))
            elif event.text is not None:
                answer = self._answer(event.request_id)
                if answer.dropped:
                    return
                sid = event.sentence_id or 0
                answer.last_sentence = sid
                self._queue_cleaned(answer, sid, answer.cleaner.clean(event.text, event.language, event.sentence_id))
            self._cond.notify_all()

    def _queue_cleaned(self, answer: "_Answer", sid: int, outputs: list) -> None:  # type: ignore[type-arg]
        for out in outputs:
            if isinstance(out, Note):
                answer.items.append(_Item(sid, "not_spoken", out.language, note=True))
            elif isinstance(out, Speak) and out.language is not None:
                answer.items.append(_Item(sid, out.text, out.language, masked=self._masked(out.text)))
        self._remask(answer, sid)

    def _on_closed(self, event: ResultDone | ResultError) -> None:
        with self._cond:
            answer = self._answer(event.request_id)
            if not answer.closed and not answer.dropped:
                # Text the cleaner still held (an unclosed link, a lone list number) is decided now.
                self._queue_cleaned(answer, answer.last_sentence, answer.cleaner.finish())
            answer.closed = True
            counts = {k: v for k, v in answer.cleaner.counts.items() if v}
            if counts:
                log.info("speech text cleaning: %s", counts)  # counts per kind, never text (6.15)
            self._check_done()
            self._cond.notify_all()

    def _on_finished(self, event: RequestFinished) -> None:
        with self._cond:
            answer = self._answers.get(event.request_id)
            if answer is not None:
                answer.finished = True
            self._cond.notify_all()

    def _on_replaced(self, event: RequestReplaced) -> None:
        with self._cond:
            answer = self._answers.get(event.request_id)
            if answer is not None:
                answer.dropped = True
            self._responses_q = deque(r for r in self._responses_q if r.deferred or r.request_id != event.request_id)
            self._since_pause_event = True
            if self._playing is not None and self._playing[1] == event.request_id:
                self._cut = True
                self._player.stop()
            self._check_done()
            self._cond.notify_all()

    def _on_cancel(self, event: RequestCancel) -> None:
        with self._cond:
            targets = [event.request_id] if event.request_id else list(self._answers)
            for rid in targets:
                answer = self._answers.get(rid)
                if answer is not None:
                    answer.dropped = True
            if event.request_id is None:
                self._responses_q.clear()  # deferred errors too (CMD-22)
                self._cues.clear()
            self._since_pause_event = True
            if event.by != "voice":
                self._paused = False
            if self._playing is not None and (event.request_id is None or self._playing[1] == event.request_id):
                self._cut = True
                self._player.stop()
            self._check_done()
            self._cond.notify_all()

    def _on_input_state(self, event: InputState) -> None:
        with self._cond:
            if event.state == "command_window" and not event.paused:
                self._intake = event.request_id
                was_voice = self._playing is not None and self._playing[0] == "answer"
                self._pause_locked()
                if not was_voice:
                    self._queue_cue("listening", "listening")
            elif event.state == "processing":
                self._intake = event.request_id
                if event.intake_cue:
                    self._queue_cue("intake_closed", "intake_closed")
            elif event.state == "idle":
                self._intake = None
            self._cond.notify_all()

    def _on_resume(self, event: OutputResume) -> None:
        with self._cond:
            if event.rewind is not None:
                answer = self._answers.get(event.rewind)
                if answer is not None and not answer.dropped:
                    answer.pos = 0
                    self._order.remove(answer.request_id)
                    self._order.append(answer.request_id)
            elif self._paused and not self._since_pause_event:
                self._count_pause_without_command()
            self._paused = False
            self._since_pause_event = False
            self._check_done()
            self._cond.notify_all()

    def _pause(self) -> None:
        with self._cond:
            self._pause_locked()
            self._cond.notify_all()

    def _pause_locked(self) -> None:
        self._paused = True
        self._since_pause_event = False
        if self._playing is not None:
            self._cut = True
            self._player.stop()
        if self._speaking:
            self._speaking = False
            self._bus.publish(SpeechState(False, until=self._clock.now()))

    # --- RUN-10 -----------------------------------------------------------------------------------

    def _masked(self, text: str) -> bool:
        lowered = text.lower()
        phrase = (self._wake_phrase() or "").strip().lower()
        return any(name in lowered for name in OWN_NAME) or (bool(phrase) and phrase in lowered)

    def _remask(self, answer: _Answer, sentence_id: int) -> None:
        """A sentence is masked if any of its parts names the wake phrase."""
        parts = [i for i in answer.items if i.sentence_id == sentence_id]
        joined = " ".join(i.text for i in parts if not i.note)
        masked = self._masked(joined) or answer.pauses.get(sentence_id, 0) >= 2
        for item in parts:
            item.masked = masked

    def _count_pause_without_command(self) -> None:
        current = self._current_answer()
        if current is None or current.pos >= len(current.items):
            return
        sid = current.items[current.pos].sentence_id
        current.pauses[sid] = current.pauses.get(sid, 0) + 1
        if current.pauses[sid] >= 2:
            self._remask(current, sid)
            log.info("wake masked after two pauses without a command")

    # --- choosing what plays ------------------------------------------------------------------------

    def _queue_cue(self, setting: str, default_name: str) -> None:
        enabled, sound = self._cue_setting(setting)
        if enabled:
            self._cues.append(_Cue(sound or default_name, setting))

    def _unfinished(self) -> bool:
        return any(a.speak and not a.finished and not a.dropped for a in self._answers.values())

    def _current_answer(self) -> _Answer | None:
        for rid in reversed(self._order):
            answer = self._answers[rid]
            if not answer.dropped and answer.pos < len(answer.items):
                return answer
        return None

    def _next(self) -> tuple[Playing, object] | None:
        if self._cues:
            return "cue", self._cues.popleft()
        if self._paused:
            for response in list(self._responses_q):
                if not response.deferred and response.request_id == self._intake:
                    self._responses_q.remove(response)
                    return "response", response
            return None
        for response in list(self._responses_q):
            if not response.deferred:
                self._responses_q.remove(response)
                return "response", response
        answer = self._current_answer()
        if answer is not None:
            return "answer", answer
        if not self._unfinished() and self._intake is None:
            for response in list(self._responses_q):
                self._responses_q.remove(response)
                return "response", response
        return None

    # --- the worker ---------------------------------------------------------------------------------

    def _loop(self) -> None:
        while True:
            with self._cond:
                choice = None
                while self._running and (choice := self._next()) is None:
                    if self._speaking:
                        self._speaking = False
                        self._bus.publish(SpeechState(False, until=self._clock.now()))
                    self._cond.wait()
                if not self._running:
                    return
                kind, what = choice  # type: ignore[misc]
                if kind == "answer":
                    answer: _Answer = what  # type: ignore[assignment]
                    index = answer.pos
                    item = answer.items[index]
                    self._playing = ("answer", answer.request_id, index)
                else:
                    self._playing = (kind, getattr(what, "request_id", None), -1)
                self._cut = False
            try:
                if kind == "cue":
                    self._play_cue(what)  # type: ignore[arg-type]
                elif kind == "response":
                    self._play_response(what)  # type: ignore[arg-type]
                else:
                    self._play_item(answer, index, item)
            except Exception:  # noqa: BLE001 - output never stops the app (NFR-5)
                log.exception("speech output failed")
            with self._cond:
                self._playing = None
                self._check_done()

    def _play_cue(self, cue: _Cue) -> None:
        if cue.samples is not None:
            self._player.play(cue.samples, cue.rate, lambda: None)
            return
        samples = cue_sound(cue.name, self._user_sounds) * float(self._cue_volume())
        self._player.play(samples, CUE_RATE, lambda: None)

    # --- previews (OutputAdmin): played by the app's player, so the echo canceller hears them -------

    def play_cue(self, name: str) -> None:
        """A cue now (a page's preview, the wake sample confirmation), at the common cue volume."""
        with self._cond:
            self._cues.append(_Cue(name, "preview"))
            self._cond.notify_all()

    def preview_voice(self, voice: str, language: str) -> None:
        """A sample sentence with ``voice`` (LNG-6), so the user hears a voice before choosing it."""
        text = voice_sample(language) or self._responses.text("no_previous", language) or "Tamakamo"
        with self._cond:
            self._responses_q.append(_Response("preview", "voice_sample", False, language, text, voice))
            self._cond.notify_all()

    def preview_response(self, code: str, language: str) -> None:
        """A standard response as it would sound in ``language`` (the Responses page, RSP-3)."""
        with self._cond:
            self._responses_q.append(_Response("preview", code, False, language))
            self._cond.notify_all()

    def play_audio(self, samples: np.ndarray, rate: int) -> None:
        """Other audio as a preview (a wake sample); never sent to a page (section 5.5)."""
        with self._cond:
            self._cues.append(_Cue("preview", "preview", np.asarray(samples, dtype=np.float32), int(rate)))
            self._cond.notify_all()

    def _play_response(self, response: _Response) -> None:
        """Delivery rules of section 4.6: words, cue or both; a cue when it cannot be spoken."""
        language = response.language or self._primary()
        if response.text is not None and response.voice is not None:
            cleaned = clean_text(response.text, language)
            if cleaned:
                self._speak(cleaned, response.voice, None)
            return
        text = self._responses.text(response.code, language)
        mode = self._responses.mode(response.code, language)
        voice = self._voice_for(language)
        spoken = False
        cue_name = OWN_CUES.get(response.code, "response")
        if mode in ("cue", "both") or not text or voice is None:
            enabled, sound = self._cue_setting(cue_name)
            if cue_name == "response" or enabled:
                self._play_cue(_Cue(sound or {"not_recognized": "low", "stopped": "drop"}.get(cue_name, "chime"), cue_name))
        if mode in ("words", "both") and text and voice is not None:
            cleaned = clean_text(text, language)
            if cleaned:
                spoken = self._speak(cleaned, voice, None)
        del spoken

    def _play_item(self, answer: _Answer, index: int, item: _Item) -> None:
        if item.note:
            self._play_note(item.language)
            with self._cond:
                if not self._cut and answer.pos == index:
                    answer.pos = index + 1
            return
        voice = self._voice_for(item.language) if item.language else None
        if voice is None:
            log.info("no voice for a part; shown, not spoken")
            with self._cond:
                if answer.pos == index:
                    answer.pos = index + 1
            return
        with self._cond:
            if not answer.synthesis_reported:
                answer.synthesis_reported = True
                self._bus.publish(RequestStageChanged(answer.request_id, "synthesis"))
        finished = self._speak(item.text, voice, answer, masked=item.masked)
        with self._cond:
            if answer.dropped:
                return
            if finished and answer.pos == index:
                answer.pos = index + 1
                answer.failures = 0
                self._bus.publish(SpeechEnd(answer.request_id))
            elif not finished and not self._cut and answer.pos == index:
                answer.failures += 1
                if answer.failures >= MAX_FAILURES:
                    log.warning("a part could not be played %d times; skipped", answer.failures)
                    answer.pos = index + 1
                    answer.failures = 0
            elif not finished and self._cut and answer.pos == index:
                # paused: resume from the start of the interrupted sentence
                start = index
                while start > 0 and answer.items[start - 1].sentence_id == item.sentence_id:
                    start -= 1
                answer.pos = start

    def _play_note(self, language: str | None) -> None:
        """The ``not_spoken`` note in place of a code block or table (section 6.15)."""
        lang = language or self._primary()
        text = self._responses.text("not_spoken", lang)
        mode = self._responses.mode("not_spoken", lang)
        voice = self._voice_for(lang)
        if mode in ("cue", "both") or not text or voice is None:
            enabled, sound = self._cue_setting("response")
            self._play_cue(_Cue(sound or "chime", "response"))
        if mode in ("words", "both") and text and voice is not None:
            cleaned = clean_text(text, lang)
            if cleaned:
                self._speak(cleaned, voice, None)

    def _speak(self, text: str, voice: str, answer: _Answer | None, masked: bool = False) -> bool:
        chunks = [c for c in self._synth.synthesize(text, voice)]
        if not chunks:
            return True
        rate = chunks[0].sample_rate
        samples = np.concatenate([c.samples for c in chunks]).astype(np.float32)
        with self._cond:
            if self._cut or (answer is not None and (answer.dropped or self._paused)):
                return False

        def on_start() -> None:
            with self._cond:
                if not self._speaking or masked:
                    self._speaking = True
                    self._bus.publish(SpeechState(True, wake_masked=masked))
                if answer is not None:
                    if not answer.playback_reported:
                        answer.playback_reported = True
                        self._bus.publish(RequestStageChanged(answer.request_id, "playback"))
                    self._bus.publish(SpeechStart(answer.request_id))

        played = self._player.play(samples, rate, on_start)
        if masked:
            threading.Timer(MASK_TAIL_S, self._unmask).start()
        return played

    def _unmask(self) -> None:
        with self._cond:
            if self._speaking:
                self._bus.publish(SpeechState(True, wake_masked=False))

    # --- speech.done --------------------------------------------------------------------------------

    def _check_done(self) -> None:
        if self._paused:
            return
        for rid in list(self._order):
            answer = self._answers[rid]
            if answer.done_published or not answer.closed:
                continue
            pending_response = any(r.request_id == rid and not r.deferred for r in self._responses_q)
            playing = self._playing is not None and self._playing[1] == rid
            left = not answer.dropped and answer.pos < len(answer.items)
            if not (pending_response or playing or left):
                answer.done_published = True
                self._bus.publish(SpeechDone(rid))
                if answer.finished or answer.dropped:
                    self._forget(rid)

    def _forget(self, request_id: str) -> None:
        # Answers stay for a rewind until a later one replaces them; keep only the last few.
        if len(self._order) > 8:
            old = self._order.pop(0)
            self._answers.pop(old, None)
