# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test providers and a harness for the request -> result loop without audio hardware (ARC-6, NFR-9).

The harness plays the part of the input pipeline by publishing ``input.state`` and ``request.received``
exactly as section 6.5 orders them, and runs the real dispatcher, actions, script runner, history
store and speech sink against test providers: a scripted LLM service, a synthesiser that tags its audio
with the text, and a player that takes real time and can be stopped.
"""

import itertools
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tamakamo.commands.actions import ActionRegistry, BuiltinActions, LlmEnvironment
from tamakamo.commands.dispatcher import Dispatcher
from tamakamo.commands.records import CommandSet, builtin_commands, parse_commands
from tamakamo.commands.scripts import ScriptRunner, ScriptsFile
from tamakamo.contracts.common import CancelToken, DeviceStatus, RequestData
from tamakamo.contracts.events import Event, InputState, RequestCancel, RequestReceived
from tamakamo.contracts.history import HistoryEntry, HistoryHead
from tamakamo.contracts.llm import LlmDelta, LlmRequest, LlmStatus
from tamakamo.contracts.output import AudioChunk, VoiceInfo
from tamakamo.core.clock import SessionClock
from tamakamo.core.files import dump_yaml, load_yaml, load_yaml_file
from tamakamo.core.responses import ResponseFiles
from tamakamo.history import HistoryFile
from tamakamo.output.speech import SpeechSink
from tamakamo.platform.process import JobProcessRunner

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
SAMPLES_PER_CHAR = 80  # 5 ms of "speech" per character


class FakeLlm:
    """``LlmService``: streams a scripted answer in small pieces; records every request."""

    def __init__(self) -> None:
        self.answers: list[str] = []
        self.requests: list[LlmRequest] = []
        self.delay = 0.01
        self.error: str | None = None
        self.cancelled = 0

    def stream(self, req: LlmRequest, cancel: CancelToken) -> Iterator[LlmDelta]:
        self.requests.append(req)
        if self.error:
            yield LlmDelta("", error=self.error)  # type: ignore[arg-type]
            return
        text = self.answers.pop(0) if self.answers else "A plain answer."
        for i in range(0, len(text), 7):
            if cancel.wait(self.delay):
                self.cancelled += 1
                return
            yield LlmDelta(text[i : i + 7], req.answer_language)

    def precheck(self, req: LlmRequest) -> str | None:
        return None

    def status(self) -> LlmStatus:
        return LlmStatus("available")


class FakeSynth:
    """``Synthesizer``: the first samples encode which text was synthesised."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self._ids = itertools.count(1)
        self.by_id: dict[int, str] = {}

    def voices(self) -> list[VoiceInfo]:
        return [VoiceInfo("voice-en", "en", RATE), VoiceInfo("voice-ru", "ru", RATE)]

    def synthesize(self, text: str, voice_id: str) -> Iterator[AudioChunk]:
        self.texts.append(text)
        tag = next(self._ids)
        self.by_id[tag] = text
        samples = np.zeros(max(len(text), 4) * SAMPLES_PER_CHAR, dtype=np.float32)
        samples[0] = tag
        yield AudioChunk(samples, RATE)


@dataclass
class Played:
    what: str  # text or "cue"
    complete: bool


class FakePlayer:
    """``Player``: takes real time, records what played and whether it was cut."""

    def __init__(self, synth: FakeSynth) -> None:
        self._synth = synth
        self._stop = threading.Event()
        self.played: list[Played] = []
        self.started: list[str] = []
        self.lock = threading.Lock()

    def play(self, samples: np.ndarray, rate: int, on_start: Callable[[], None]) -> bool:
        self._stop.clear()
        what = self._synth.by_id.get(int(samples[0]), "cue") if samples[0] >= 1 and float(samples[0]).is_integer() else "cue"
        on_start()
        with self.lock:
            self.started.append(what)
        stopped = self._stop.wait(len(samples) / rate)
        with self.lock:
            self.played.append(Played(what, not stopped))
        return not stopped

    def stop(self) -> None:
        self._stop.set()

    def device(self) -> DeviceStatus:
        return DeviceStatus("Test speakers", True)

    def texts(self, complete_only: bool = True) -> list[str]:
        with self.lock:
            return [p.what for p in self.played if p.what != "cue" and (p.complete or not complete_only)]

    def cues(self) -> int:
        with self.lock:
            return sum(1 for p in self.played if p.what == "cue")


class MemoryHistory:
    """A minimal ``HistoryStore`` used when the real store is not under test."""

    def __init__(self) -> None:
        self.entries: dict[str, HistoryEntry] = {}
        self.order: list[str] = []
        self.lock = threading.Lock()

    def begin(self, request_id: str, head: HistoryHead) -> None:
        with self.lock:
            self.entries[request_id] = HistoryEntry(
                id=f"e-{request_id}", request_id=request_id, t=head.t, source=head.source, command_id=head.command_id,
                title=head.title, phrase=head.phrase, data=head.data, answer=None, status=None, context=head.context,
                repeats=head.repeats, background=head.background,
            )  # fmt: skip
            self.order.append(request_id)

    def update(self, request_id: str, **fields: Any) -> None:
        from dataclasses import replace

        with self.lock:
            if request_id in self.entries:
                self.entries[request_id] = replace(self.entries[request_id], **fields)

    def finish(self, request_id: str, status: str, stopped_at=None, error=None) -> None:  # type: ignore[no-untyped-def]
        from dataclasses import replace

        with self.lock:
            if request_id in self.entries:
                self.entries[request_id] = replace(self.entries[request_id], status=status, stopped_at=stopped_at, error=error)

    def recent(self, n: int, for_context: bool = True, before: str | None = None) -> list[HistoryEntry]:
        with self.lock:
            done = [self.entries[r] for r in self.order if self.entries[r].context and self.entries[r].status == "done"]
        return done[-n:] if n else []

    def last_answer(self, exclude: str | None = None) -> HistoryEntry | None:
        with self.lock:
            for rid in reversed(self.order):
                e = self.entries[rid]
                if rid != exclude and e.status == "done" and e.answer is not None and e.answer.segments and e.repeatable:
                    return e
        return None

    def explain_source(self, exclude: str | None) -> HistoryEntry | None:
        with self.lock:
            for rid in reversed(self.order):
                e = self.entries[rid]
                if rid != exclude and e.answer is not None and e.answer.segments and e.status is not None:
                    return e
        return None

    def entry(self, request_id: str) -> HistoryEntry:
        with self.lock:
            return self.entries[request_id]


SCRIPTS_YAML = """
version: 1
scripts:
{scripts}
"""


@dataclass
class Loop:
    bus: Any
    dispatcher: Dispatcher
    sink: SpeechSink
    llm: FakeLlm
    synth: FakeSynth
    player: FakePlayer
    history: Any
    scripts: ScriptsFile
    runner: ScriptRunner
    commands: CommandSet
    ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))

    # --- the input side -----------------------------------------------------------------------------

    def intake(self, command_id: str | None, text: str | None = None, *, language: str = "en",
               speech_after_pause: bool = False, aborted: str | None = None, error: str | None = None,
               intake_cue: bool = True) -> str:  # fmt: skip
        """One voice intake, in the order of section 6.5."""
        rid = f"r{next(self.ids)}"
        self.bus.publish(InputState("command_window", "ok", False, rid))
        if command_id is not None and aborted is None:
            self.bus.publish(InputState("processing", "ok", False, rid, intake_cue=intake_cue))
        data = RequestData(text or "", language, "vad", error) if (text is not None or error) else None
        self.bus.publish(RequestReceived(rid, "voice", command_id, data, aborted, speech_after_pause))  # type: ignore[arg-type]
        self.bus.publish(InputState("idle", "ok", False))
        return rid

    def text_request(self, command_id: str, text: str | None = None, language: str = "en") -> str:
        rid = f"t{next(self.ids)}"
        data = RequestData(text, language) if text is not None else None
        self.bus.publish(RequestReceived(rid, "text", command_id, data))
        return rid

    def manual_stop(self, by: str = "key") -> None:
        self.bus.publish(RequestCancel(by))  # type: ignore[arg-type]

    # --- waiting ------------------------------------------------------------------------------------

    def events(self, topic: str | None = None) -> list[Event]:
        return self.bus.of(topic) if topic else list(self.bus.events)

    def wait(self, predicate: Callable[[], bool], timeout: float = 10.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError("condition not reached in time")

    def finished(self, rid: str) -> bool:
        return any(e.request_id == rid for e in self.bus.of("request.finished"))

    def speaking(self, text_part: str) -> bool:
        with self.player.lock:
            return bool(self.player.started) and text_part in self.player.started[-1]

    def entry(self, request_id: str) -> HistoryEntry:
        found = self.entry_or_none(request_id)
        assert found is not None, f"no history entry for {request_id}"
        return found

    def entry_or_none(self, request_id: str) -> HistoryEntry | None:
        open_id = getattr(self.history, "entry_id", lambda rid: None)(request_id)
        if open_id is not None:
            return self.history.entry(open_id)
        if isinstance(self.history, MemoryHistory):
            return self.history.entries.get(request_id)
        return next((e for e in self.history.page(None, 10000) if e.request_id == request_id), None)

    def close(self) -> None:
        self.sink.close()
        self.runner.kill_all("exit")
        self.dispatcher.wait_idle(5)


def make_loop(tmp_path: Path, recording_bus: Any, *, history: Any = None, extra_commands: Sequence[Mapping[str, Any]] = (),
              scripts: str = "", llm_service: Any = None) -> Loop:  # fmt: skip
    bus = recording_bus
    builtin = load_yaml_file(ROOT / "builtin" / "en.yaml").data
    titles = {"echo": "Echo", "question": "Question", "repeat": "Repeat", "explain": "Explain more", "stop": "Stop"}
    records = builtin_commands(builtin, "en", titles) + [dict(c) for c in extra_commands]
    commands, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": records})))
    assert not errors, errors
    scripts_file = ScriptsFile(tmp_path / "scripts.yaml")
    if scripts:
        (tmp_path / "scripts.yaml").write_text(SCRIPTS_YAML.format(scripts=scripts), encoding="utf-8")
        assert scripts_file.load() == []
    llm = FakeLlm()
    runner = ScriptRunner(JobProcessRunner(), python=sys.executable)
    env = LlmEnvironment(
        service=llm_service or llm,  # type: ignore[arg-type]
        output_languages=lambda: ["en", "ru"],
        primary_data=lambda: "en",
        script_voices=lambda: {},
        prompts=lambda: builtin["prompts"],
        english_name=lambda code: {"en": "English", "ru": "Russian", "it": "Italian"}.get(code, code),
        commands=lambda: commands,  # type: ignore[arg-type]
    )
    registry = ActionRegistry([BuiltinActions(env, scripts_file, runner)])
    store = history if history is not None else HistoryFile(tmp_path / "history" / "history.jsonl", bus.bus)
    dispatcher = Dispatcher(bus, lambda: commands, registry, store, runner)  # type: ignore[arg-type]
    dispatcher.start()
    responses = ResponseFiles(ROOT / "responses", None)
    responses.load()
    synth = FakeSynth()
    player = FakePlayer(synth)
    sink = SpeechSink(
        bus, synth, player, responses, SessionClock(),  # type: ignore[arg-type]
        voice_for=lambda lang: {"en": "voice-en", "ru": "voice-ru"}.get(lang),
    )  # fmt: skip
    sink.start()
    return Loop(bus, dispatcher, sink, llm, synth, player, store, scripts_file, runner, commands)
