# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pipeline ``phrase_command_data`` on a file source (V4, ARC-14; section 6.5; CMD-10, CMD-25).

Synthetic audio and scripted engines: the wake detector fires at a given position, the command
recogniser decides at a given position, the VAD follows the level. The real pipeline, EchoStage and
file source run on their own threads exactly as with a microphone.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pytest

from tamakamo.contracts.events import RequestCancel, SpeechState
from tamakamo.contracts.input import SAMPLE_RATE, CommandResult, Detection, PhraseEntry, Request, Transcript
from tamakamo.core.clock import SessionClock
from tamakamo.input.echo import EchoStage
from tamakamo.input.pipeline import Engines, PhraseCommandDataPipeline
from tamakamo.input.service import InputContext
from tamakamo.input.sources import FileSource

S = SAMPLE_RATE


def at(seconds: float) -> int:
    return int(seconds * S)


def audio(total_s: float, speech: list[tuple[float, float]]) -> np.ndarray:
    rng = np.random.default_rng(1)
    x = 0.001 * rng.standard_normal(at(total_s)).astype(np.float32)
    for begin, end in speech:
        t = np.arange(at(end) - at(begin)) / S
        x[at(begin) : at(end)] += (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return x


class LevelVad:
    def speech_prob(self, frame: np.ndarray) -> float:
        return 1.0 if frame.size and float(np.sqrt(np.mean(frame**2))) > 0.02 else 0.0

    def reset(self) -> None:
        pass


@dataclass
class OnceDetector:
    trigger: int | None
    name: str = "fake"
    fired: bool = False

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        if self.trigger is not None and not self.fired and position + frame.size >= self.trigger:
            self.fired = True
            return Detection(self.name, self.trigger, 0.9, phrase_end=self.trigger)
        return None

    def reset(self) -> None:
        pass


@dataclass
class ScriptedRecognizer:
    phrase: str | None
    decide_at: int
    end: int
    position: int = 0
    phrases: list[str] = field(default_factory=list)
    trap: list[str] = field(default_factory=list)
    starts: list[int] = field(default_factory=list)

    def set_phrases(self, phrases: list[str], trap_words: list[str]) -> None:
        self.phrases, self.trap = list(phrases), list(trap_words)

    def unknown_words(self, words: list[str]) -> list[str]:
        return []

    def start(self, position: int) -> None:
        self.position = position
        self.starts.append(position)

    def feed(self, frame: np.ndarray) -> CommandResult | None:
        self.position += frame.size
        if self.phrase is not None and self.position >= self.decide_at:
            phrase, self.phrase = self.phrase, None
            return CommandResult(phrase, phrase, 0.97, self.end)
        return None

    def partial(self) -> str:
        return ""

    def finish(self) -> CommandResult | None:
        return None


class FakeData:
    languages = frozenset({"en", "ru"})

    def __init__(self, text: str = "data words", fail: bool = False) -> None:
        self.text, self.fail = text, fail
        self.calls: list[tuple[float, str]] = []

    def transcribe(self, samples: np.ndarray, language: str) -> Transcript:
        self.calls.append((samples.size / S, language))
        if self.fail:
            raise RuntimeError("recogniser broke")
        return Transcript(self.text, language)


class Phrases:
    def __init__(self, *entries: PhraseEntry) -> None:
        self._entries = list(entries)
        self.version = 1

    def entries(self, language: str) -> list[PhraseEntry]:
        return self._entries


ECHO = PhraseEntry("echo", ("echo",), "en", "required")
STOP = PhraseEntry("stop", ("stop",), None, "none", intake_cue=False)
NOTE = PhraseEntry("note", ("note",), "en", "required", data_max_seconds=2.0)


class Harness:
    def __init__(self, bus, samples: np.ndarray, *, trigger: float | None, phrase: str | None, decide: float,
                 command_end: float, entries: tuple[PhraseEntry, ...] = (ECHO, STOP, NOTE), data: FakeData | None = None,
                 settings: dict | None = None) -> None:  # fmt: skip
        self.bus = bus
        self.recognizer = ScriptedRecognizer(phrase, at(decide), at(command_end))
        self.data = data or FakeData()
        self.engines = Engines(LevelVad(), LevelVad(), [OnceDetector(at(trigger) if trigger is not None else None)],
                               self.recognizer, self.data)  # fmt: skip
        self.source = FileSource(samples=samples, tail_s=8.0)
        self.echo = EchoStage(self.source, SessionClock())
        self.requests: list[Request] = []
        self.done = threading.Event()
        self.pipeline = PhraseCommandDataPipeline(settings or {}, self.engines)
        self.ctx = InputContext(
            phrases=Phrases(*entries), components=None, providers=None, events=bus, llm=None,
            language=lambda: "en", trap_words_source=lambda: ["the", "and"], mic_state=lambda: "ok",
            engines=lambda: self.engines,
        )  # fmt: skip

    def emit(self, request: Request) -> None:
        self.requests.append(request)
        self.done.set()

    def run(self, until: Callable[[], bool] | None = None, timeout: float = 20.0) -> Request:
        self.pipeline.start(self.echo, self.ctx, self.emit)
        assert self.done.wait(timeout), "no request emitted"
        if until is not None:
            end = time.monotonic() + timeout
            while not until() and time.monotonic() < end:
                time.sleep(0.01)
        self.pipeline.stop("exit")
        return self.requests[0]


@pytest.fixture
def bus(recording_bus):  # type: ignore[no-untyped-def]
    return recording_bus


def states(bus) -> list[str]:  # type: ignore[no-untyped-def]
    return [e.state for e in bus.of("input.state")]


def test_wake_command_and_data_in_one_breath(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(6.0, [(1.0, 1.6), (1.65, 2.2), (2.7, 3.7)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2)
    request = h.run()
    assert request.command_id == "echo" and request.aborted is None
    assert request.data is not None and request.data.text == "data words" and request.data.evidence == "vad"
    assert h.recognizer.starts[0] == at(1.6) - at(0.7)  # pre-roll before the trigger
    assert "echo" in h.recognizer.phrases and h.recognizer.trap == ["the", "and"]
    duration, language = h.data.calls[0]
    assert language == "en" and 0.9 < duration < 3.5  # from the end of the command to the end of data
    assert states(bus)[:5] == ["idle", "command_window", "recording", "processing", "idle"]
    processing = [e for e in bus.of("input.state") if e.state == "processing"][0]
    assert processing.intake_cue is True and processing.request_id == request.request_id


def test_command_without_data_closes_at_once(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(5.0, [(1.0, 1.6), (1.65, 2.0)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="stop", decide=2.3, command_end=2.0)
    request = h.run()
    assert request.command_id == "stop" and request.data is None
    assert states(bus)[:4] == ["idle", "command_window", "processing", "idle"]
    assert [e for e in bus.of("input.state") if e.state == "processing"][0].intake_cue is False
    assert h.data.calls == []


def test_required_data_never_spoken_gives_an_empty_request(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(9.0, [(1.0, 1.6), (1.65, 2.2)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2)
    request = h.run()
    assert request.command_id == "echo" and request.data is None  # commands answers no_data
    assert h.data.calls == []


def test_data_length_limit_closes_continuous_speech(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(14.0, [(1.0, 1.6), (1.65, 2.2), (2.6, 13.0)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="note", decide=2.5, command_end=2.2)
    request = h.run()
    assert request.command_id == "note" and request.data is not None
    duration = h.data.calls[0][0]
    assert duration < 3.0  # the command's own 2 s limit counted from the decision, not the 30 s default


def test_no_command_in_the_window(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(9.0, [(1.0, 1.6)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase=None, decide=99, command_end=99)
    request = h.run()
    assert request.command_id is None and request.aborted is None


def test_recogniser_failure_is_reported_in_the_data(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(6.0, [(1.0, 1.6), (1.65, 2.2), (2.7, 3.7)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2, data=FakeData(fail=True))
    request = h.run()
    assert request.data is not None and request.data.error == "recognition_failed"


def test_masked_wake_is_ignored(bus) -> None:  # type: ignore[no-untyped-def]
    """RUN-10: while a sentence naming the wake phrase plays, detections are ignored."""
    samples = audio(4.0, [(1.0, 1.6)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2)
    gate = threading.Event()
    read = h.source.read
    h.source.read = lambda timeout: read(timeout) if gate.wait(10) else None  # type: ignore[method-assign]
    h.pipeline.start(h.echo, h.ctx, h.emit)
    bus.publish(SpeechState(True, wake_masked=True))
    bus.bus.flush()
    gate.set()
    h.source.finished.wait(10)
    h.pipeline.stop("exit")
    assert h.requests == [] and "command_window" not in states(bus)


def test_manual_stop_aborts_an_open_intake(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(30.0, [(1.0, 1.6), (1.65, 2.2), (2.6, 29.0)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2,
                settings={"data_max_seconds": 25})  # fmt: skip
    h.pipeline.start(h.echo, h.ctx, h.emit)
    deadline = time.monotonic() + 10
    while "recording" not in states(bus) and time.monotonic() < deadline:
        time.sleep(0.01)
    bus.publish(RequestCancel("key"))
    assert h.done.wait(10)
    h.pipeline.stop("exit")
    assert h.requests[0].aborted == "cancel" and h.requests[0].command_id is None


def test_listening_pause_ends_the_intake_with_pause(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(30.0, [(1.0, 1.6), (1.65, 2.2), (2.6, 29.0)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase="echo", decide=2.5, command_end=2.2,
                settings={"data_max_seconds": 25})  # fmt: skip
    h.pipeline.start(h.echo, h.ctx, h.emit)
    deadline = time.monotonic() + 10
    while "recording" not in states(bus) and time.monotonic() < deadline:
        time.sleep(0.01)
    h.pipeline.stop("pause")
    assert h.requests and h.requests[0].aborted == "pause"
    last = bus.of("input.state")[-1]
    assert last.state == "idle" and last.paused is True


def test_speech_after_the_pause_is_measured_after_the_sound_stopped(bus) -> None:  # type: ignore[no-untyped-def]
    samples = audio(9.0, [(1.0, 1.6)])
    h = Harness(bus.bus, samples, trigger=1.6, phrase=None, decide=99, command_end=99)
    h.run()
    assert h.requests[0].speech_after_pause is False  # silence after the trigger
