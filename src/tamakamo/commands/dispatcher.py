# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dispatcher and ``RequestTracker`` (D17, D28; sections 6.4, 6.6, 6.9, 6.10; CMD-13, CMD-20 ... CMD-23).

There is no queue: an accepted command replaces the unfinished answer. The tracker:

- checks readiness, data and the type's precheck before any replacement; a refusal answers with its
  standard response and leaves the unfinished answer untouched;
- replaces by the type's ``on_replace``: ``cancel`` closes the action, ``mute`` keeps it running
  without sound (a foreground script);
- handles "stop" (``stops_all``) and manual Stop: everything except background tasks ends;
- handles a "repeat" (``current_answer: rewind``) during a sounding answer by rewinding it;
- records the sounding answer when an intake opens, for "repeat" and "explain more";
- runs each action on its own thread, splits its text into sentences and publishes the results;
- records history and publishes ``request.finished`` exactly once per command request;
- keeps background tasks (``task.state``) and their deferred errors.

The order of events follows section 5.1 ("Output pause and resume") and the table of section 6.10.
"""

import itertools
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from tamakamo.commands.actions import ActionRegistry
from tamakamo.commands.records import CommandRecord, CommandSet
from tamakamo.commands.scripts import ScriptRunner, TaskListener
from tamakamo.commands.segmenter import Segmenter, SentencePart
from tamakamo.contracts.commands import (
    ActionCall,
    ActionDone,
    ActionError,
    ActionSay,
    ActionShow,
    TaskInfo,
)
from tamakamo.contracts.common import Answer, ErrorInfo, RequestData, RequestStage, Segment
from tamakamo.contracts.core import EventBus
from tamakamo.contracts.descriptors import ActionTypeInfo
from tamakamo.contracts.events import (
    ActionFailed,
    ActionFinished,
    ActionSaid,
    ActionShown,
    ActionStarted,
    InputState,
    OutputResume,
    RequestCancel,
    RequestFinished,
    RequestReceived,
    RequestReplaced,
    RequestStageChanged,
    ResultDone,
    ResultError,
    ResultSay,
    ResultShow,
    SpeechDone,
    SpeechStart,
    TaskState,
)
from tamakamo.contracts.history import HistoryEntry, HistoryHead, HistoryStore
from tamakamo.contracts.input import PhraseEntry
from tamakamo.core.clock import CancelFlag

log = logging.getLogger(__name__)

STAGE_ORDER: dict[str, int] = {"working": 0, "llm": 1, "script": 1, "synthesis": 2, "playback": 3}
TASK_LINES = 100


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class _Req:
    request_id: str
    command: CommandRecord
    info: ActionTypeInfo
    source: str
    data: RequestData | None
    token: CancelFlag
    speak: bool
    record: bool
    stage: RequestStage = "working"
    segmenter: Segmenter = field(default_factory=Segmenter)
    segments: list[Segment] = field(default_factory=list)
    history_sentence: int | None = None  # the sentence the latest history segment belongs to
    sentence: list[str] = field(default_factory=list)
    complete: bool = False
    result_closed: bool = False
    error: str | None = None
    speech_started: bool = False
    speech_done: bool = False
    finished: bool = False  # request.finished published
    closed: bool = False  # history finished
    replaced: bool = False
    muted: bool = False
    interrupted: bool = False
    background: bool = False
    repeats: str | None = None
    next_sentence: int = 0
    said: bool = False

    @property
    def is_script(self) -> bool:
        return self.command.action_type == "script.run"


@dataclass
class _Task:
    task_id: str
    command: CommandRecord
    started_at: str
    lines: list[str] = field(default_factory=list)


class _Context:
    """``ActionContext`` for one request (plus what the built-in types use internally)."""

    def __init__(self, dispatcher: "Dispatcher", req_id: str, command: CommandRecord, token: CancelFlag,
                 current: HistoryEntry | None, replaces: str | None) -> None:  # fmt: skip
        self._d = dispatcher
        self.request_id = req_id
        self.command = command
        self.cancel = token
        self.current_answer = current
        self.replaces = replaces
        self.selected: dict[str, Any] = {}
        self.ui_language = dispatcher.ui_language()
        self.store = dispatcher.history

    def history(self, n: int, before: str | None = None) -> list[HistoryEntry]:
        if n <= 0:
            return []
        return self._d.history.recent(n, True, before)

    def explain_source(self) -> HistoryEntry | None:
        return self._d.history.explain_source(self.replaces)

    def interrupt(self, request_id: str) -> None:
        self._d._interrupt(request_id)


class Dispatcher(TaskListener):
    """Contracts ``PhraseBook`` and ``CommandsAdmin``; the bus side of ``commands``."""

    def __init__(
        self,
        bus: EventBus,
        commands: Callable[[], CommandSet],
        registry: ActionRegistry,
        history: HistoryStore,
        runner: ScriptRunner,
        *,
        primary_data: Callable[[], str] = lambda: "en",
        readiness: Callable[[CommandRecord], str | None] = lambda command: None,
        ui_language: Callable[[], str] = lambda: "en",
        history_enabled: Callable[[], bool] = lambda: True,
        now: Callable[[], str] = utc_now,
    ) -> None:
        self._bus = bus
        self._commands = commands
        self._registry = registry
        self.history = history
        self._runner = runner
        runner.listener = self
        self._primary_data = primary_data
        self._readiness = readiness
        self.ui_language = ui_language
        self._history_enabled = history_enabled
        self._now = now
        self._lock = threading.RLock()
        self._requests: dict[str, _Req] = {}
        self._unfinished: str | None = None
        self._sounding: HistoryEntry | None = None
        self._tasks: dict[str, _Task] = {}
        self._task_requests: dict[str, _Req] = {}
        self._stop_ids = itertools.count(1)
        self._threads: list[threading.Thread] = []
        self._phrase_version = 0
        self._subscription = None

    def start(self) -> None:
        self._subscription = self._bus.subscribe(
            "commands",
            {
                "request.received": self._on_request,
                "input.state": self._on_input_state,
                "request.cancel": self._on_cancel,
                "request.stage": self._on_stage,
                "speech.start": self._on_speech_start,
                "speech.done": self._on_speech_done,
            },
        )

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Wait for every action thread (tests and shutdown)."""
        for thread in list(self._threads):
            thread.join(timeout)
        return not any(t.is_alive() for t in self._threads)

    # --- PhraseBook ---------------------------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._phrase_version

    def commands_changed(self, version: int) -> None:
        self._phrase_version = version

    def entries(self, language: str) -> list[PhraseEntry]:
        out = []
        for command in self._commands().commands:
            phrases = command.phrases.get(language)
            if not command.enabled or not phrases:
                continue
            info = self._registry.info(command.action_type)
            out.append(
                PhraseEntry(
                    command_id=command.id,
                    phrases=tuple(phrases),
                    data_language=command.resolved_data_language(self._primary_data()),
                    data_mode=command.data_mode,  # type: ignore[arg-type]
                    data_max_seconds=command.data_max_seconds,
                    intake_cue=not (info is not None and info.stops_all),
                )
            )
        return out

    # --- CommandsAdmin ------------------------------------------------------------------------------

    def tasks(self) -> list[TaskInfo]:
        with self._lock:
            return [
                TaskInfo(t.task_id, t.command.id, t.command.title, t.started_at, tuple(t.lines[-10:]))
                for t in self._tasks.values()
            ]

    def stop_task(self, task_id: str) -> None:
        running = self._runner.by_request(task_id)
        if running is not None and running.background:
            self._runner.kill(running, "task_stop")

    # --- events -------------------------------------------------------------------------------------

    def _on_input_state(self, event: InputState) -> None:
        if event.state == "command_window":
            with self._lock:
                self._sounding = self._sounding_snapshot()

    def _on_stage(self, event: RequestStageChanged) -> None:
        with self._lock:
            req = self._requests.get(event.request_id)
            if req is not None and STAGE_ORDER[event.stage] > STAGE_ORDER[req.stage]:
                req.stage = event.stage

    def _on_speech_start(self, event: SpeechStart) -> None:
        with self._lock:
            req = self._requests.get(event.request_id)
            if req is not None:
                req.speech_started = True

    def _on_speech_done(self, event: SpeechDone) -> None:
        with self._lock:
            req = self._requests.get(event.request_id)
            if req is not None:
                req.speech_done = True
                self._maybe_close(req)

    def _on_cancel(self, event: RequestCancel) -> None:
        if event.by == "voice":
            return  # published by this module, already handled
        if event.request_id is not None:
            with self._lock:
                req = self._requests.get(event.request_id)
                if req is not None:
                    self._stop_request(req)
            return
        self._cancel_all(event.by)
        if event.by != "exit":
            sid = f"stop-{next(self._stop_ids)}"
            self._bus.publish(ResultSay(sid, standard="stopped"))
            self._bus.publish(ResultDone(sid))

    # --- requests -----------------------------------------------------------------------------------

    def _on_request(self, event: RequestReceived) -> None:
        voice = event.source == "voice"

        def resume(rewind: str | None = None) -> None:
            if voice:
                self._bus.publish(OutputResume(event.request_id, rewind))

        with self._lock:
            current = self._sounding if voice else self._sounding_snapshot()
            self._sounding = None
            if event.aborted is not None:
                resume()
                return
            if event.command_id is None:
                if self._unfinished is None or event.speech_after_pause:
                    self._respond(event.request_id, "not_recognized")
                resume()
                return
            command = self._commands().get(event.command_id)
            info = self._registry.info(command.action_type) if command is not None else None
            if command is None or info is None or not command.enabled:
                self._respond(event.request_id, "not_ready")
                resume()
                return
            refusal = self._refusal(command, info, event.data)
            token = CancelFlag()
            ctx = _Context(self, event.request_id, command, token, current, self._unfinished)
            call = ActionCall(command.action_type, command.id, dict(command.params), event.data)
            speak = command.speak and "say" in info.results and not (
                command.action_type == "script.run" and command.params.get("run") == "background"
            )
            req = _Req(
                event.request_id, command, info, event.source, event.data, token, speak,
                record=command.record_history and self._history_enabled(),
                background=command.action_type == "script.run" and command.params.get("run") == "background",
            )  # fmt: skip

            if refusal is None and info.stops_all:
                self._voice_stop(req)
                resume()
                self._bus.publish(RequestFinished(req.request_id))
                return
            if refusal is None and info.current_answer == "rewind" and current is not None:
                req.repeats = current.repeats or current.id
                self._begin(req)
                self._finish_entry(req, "done")
                self._bus.publish(OutputResume(event.request_id, rewind=current.request_id))
                self._bus.publish(RequestFinished(req.request_id))
                return
            if refusal is None:
                try:
                    refusal = self._registry.precheck(call, ctx)
                except Exception:  # noqa: BLE001 - a failing precheck never stops the app
                    log.exception("precheck of %s failed", command.action_type)
                    refusal = "failed"  # type: ignore[assignment]
            if refusal is not None:
                if refusal != "busy":
                    self._begin(req)
                    req.error = refusal
                    self._finish_entry(req, "error", error=refusal)
                self._respond(event.request_id, refusal)
                resume()
                return

            selected_repeat: HistoryEntry | None = ctx.selected.get("repeat")
            if selected_repeat is not None:
                req.repeats = selected_repeat.repeats or selected_repeat.id
            self._begin(req)
            old = self._requests.get(self._unfinished) if self._unfinished else None
            if old is not None:
                self._replace(old)
            self._requests[req.request_id] = req
            self._unfinished = req.request_id
            self._bus.publish(RequestStageChanged(req.request_id, "working", speak=speak))
            if old is not None and not old.finished:
                old.finished = True
                self._bus.publish(RequestFinished(old.request_id))
                self._maybe_close(old)
            resume()
            thread = threading.Thread(target=self._run, args=(req, call, ctx), daemon=True, name=f"action-{req.request_id}")
            self._threads = [t for t in self._threads if t.is_alive()] + [thread]
            thread.start()

    def _refusal(self, command: CommandRecord, info: ActionTypeInfo, data: RequestData | None) -> str | None:
        if not info.ready or self._readiness(command) is not None:
            return "not_ready"
        if data is not None and data.error:
            return "recognition_failed"
        if command.data_mode == "required" and (data is None or not data.text.strip()):
            return "no_data"
        return None

    def _respond(self, request_id: str, code: str) -> None:
        self._bus.publish(ResultSay(request_id, standard=code))  # type: ignore[arg-type]
        self._bus.publish(ResultError(request_id, code))

    def _replace(self, old: _Req) -> None:
        self._bus.publish(RequestReplaced(old.request_id))
        old.replaced = True
        if not old.speech_started and old.record:
            self._update(old, repeatable=False)
        if old.result_closed:
            return
        if old.info.on_replace == "mute":
            old.muted = True
        else:
            old.token.cancel()

    def _voice_stop(self, req: _Req) -> None:
        self._bus.publish(RequestCancel("voice"))
        self._cancel_all("voice")
        self._begin(req)
        self._bus.publish(ResultSay(req.request_id, standard="stopped"))
        self._bus.publish(ResultDone(req.request_id))
        self._finish_entry(req, "done")

    def _cancel_all(self, by: str) -> None:
        """Stop (CMD-22): every request and foreground script; background tasks only on exit."""
        with self._lock:
            for req in list(self._requests.values()):
                self._stop_request(req)
            self._unfinished = None
        self._runner.kill_foreground("stop")
        if by == "exit":
            self._runner.kill_all("exit")

    def _stop_request(self, req: _Req) -> None:
        req.token.cancel()
        req.interrupted = True
        if not req.closed:
            self._finish_entry(req, "interrupted", stopped_at=req.stage)
        if not req.finished:
            req.finished = True
            self._bus.publish(RequestFinished(req.request_id))
        self._requests.pop(req.request_id, None)
        if self._unfinished == req.request_id:
            self._unfinished = None

    def _interrupt(self, request_id: str) -> None:
        """A foreground script restarted by ``if_running: restart``: interrupted at ``script``, no error."""
        with self._lock:
            req = self._requests.get(request_id)
            if req is not None:
                req.stage = "script"
                self._stop_request(req)

    # --- running ------------------------------------------------------------------------------------

    def _run(self, req: _Req, call: ActionCall, ctx: _Context) -> None:
        kind = req.command.action_type
        if kind.startswith("llm."):
            self._set_stage(req, "llm")
        elif kind == "script.run":
            self._set_stage(req, "script")
        self._bus.publish(ActionStarted(req.request_id))
        ended = False
        try:
            for item in self._registry.run(call, ctx):
                with self._lock:
                    if req.token.cancelled:
                        break
                    if isinstance(item, ActionSay):
                        self._on_say(req, item)
                    elif isinstance(item, ActionShow):
                        self._on_show(req, item)
                    elif isinstance(item, ActionDone):
                        self._on_done(req)
                        ended = True
                        break
                    elif isinstance(item, ActionError):
                        self._on_error(req, item.code)
                        ended = True
                        break
        except Exception:  # noqa: BLE001 - an action failure never stops the app (NFR-5)
            log.exception("action %s failed", kind)
            with self._lock:
                if not req.token.cancelled:
                    self._on_error(req, "failed")
                    ended = True
        with self._lock:
            if not ended:
                self._stream_ended_early(req)

    def _stream_ended_early(self, req: _Req) -> None:
        """A cancelled stream: a replaced request gets ``result.done`` and closes ``interrupted``."""
        if req.interrupted or req.closed:
            return
        if req.replaced:
            req.result_closed = True
            self._bus.publish(ResultDone(req.request_id))
            self._finish_entry(req, "interrupted", stopped_at=req.stage)
            self._requests.pop(req.request_id, None)
        elif not req.token.cancelled:
            self._on_done(req)

    def _set_stage(self, req: _Req, stage: RequestStage) -> None:
        with self._lock:
            if STAGE_ORDER[stage] > STAGE_ORDER[req.stage]:
                req.stage = stage
        self._bus.publish(RequestStageChanged(req.request_id, stage))

    def _on_say(self, req: _Req, item: ActionSay) -> None:
        if not req.said:
            req.said = True
            self._bus.publish(ActionSaid(req.request_id))
        if req.is_script:
            sid = req.next_sentence
            req.next_sentence += 1
            parts = [SentencePart(item.text.rstrip("\r\n") + "\n", item.language, sid, True)]
        else:
            parts = req.segmenter.feed(item.text, item.language)
        self._emit(req, parts)

    def _on_show(self, req: _Req, item: ActionShow) -> None:
        self._bus.publish(ActionShown(req.request_id))
        text = item.text.rstrip("\r\n")
        _append_segment(req.segments, None, text + "\n")
        if req.command.show:
            self._bus.publish(ResultShow(req.request_id, text))
        self._update(req, answer=Answer(tuple(req.segments)))

    def _emit(self, req: _Req, parts: list[SentencePart]) -> None:
        if not parts:
            return
        for part in parts:
            if req.segments and part.sentence_id != req.history_sentence and not req.segments[-1].text.endswith((" ", "\n")):
                # The segmenter drops the space between sentences (speech needs none); history keeps it, or
                # the chat, the export and the model's context would read "Paris.It's".
                req.segments[-1] = replace(req.segments[-1], text=req.segments[-1].text + " ")
            req.history_sentence = part.sentence_id
            _append_segment(req.segments, part.language, part.text)
            if req.speak and not req.muted:
                self._bus.publish(
                    ResultSay(req.request_id, text=part.text, language=part.language, sentence_id=part.sentence_id)
                )
            req.sentence.append(part.text)
            if part.last:
                sentence = "".join(req.sentence).strip()
                req.sentence.clear()
                if req.command.show and sentence:
                    self._bus.publish(ResultShow(req.request_id, sentence))
        self._update(req, answer=Answer(tuple(req.segments)))

    def _on_done(self, req: _Req) -> None:
        if not req.is_script:
            self._emit(req, req.segmenter.flush())
        req.complete = True
        req.result_closed = True
        self._bus.publish(ActionFinished(req.request_id))
        self._update(req, complete=True)
        if req.background:
            self._start_task(req)
            return
        self._bus.publish(ResultDone(req.request_id))
        self._maybe_close(req)

    def _on_error(self, req: _Req, code: str) -> None:
        if not req.is_script:
            self._emit(req, req.segmenter.flush())
        req.error = code
        req.result_closed = True
        self._bus.publish(ActionFailed(req.request_id, code))
        deferred = req.muted or (req.replaced and req.is_script)
        if deferred and code in ("script_failed", "script_timeout"):
            self._bus.publish(ResultSay(req.request_id, standard=code, deferred=True))  # type: ignore[arg-type]
        elif not req.replaced:
            self._bus.publish(ResultSay(req.request_id, standard=code))  # type: ignore[arg-type]
        self._bus.publish(ResultError(req.request_id, code))
        self._maybe_close(req)

    def _maybe_close(self, req: _Req) -> None:
        """Close the entry and publish ``request.finished`` once the answer is complete (6.4 step 6)."""
        if req.closed or not req.result_closed:
            return
        if req.finished:
            # replaced or muted: closes on result.done / result.error alone
            status = "error" if req.error else ("done" if req.muted else "interrupted")
            stopped_at = req.stage if status == "interrupted" else None
            self._finish_entry(req, status, stopped_at=stopped_at, error=req.error)
            self._requests.pop(req.request_id, None)
            return
        if req.speak and not req.speech_done:
            return
        self._finish_entry(req, "error" if req.error else "done", error=req.error)
        req.finished = True
        self._requests.pop(req.request_id, None)
        if self._unfinished == req.request_id:
            self._unfinished = None
        self._bus.publish(RequestFinished(req.request_id))

    # --- background tasks ---------------------------------------------------------------------------

    def _start_task(self, req: _Req) -> None:
        task = _Task(req.request_id, req.command, self._now())
        self._tasks[req.request_id] = task
        self._bus.publish(TaskState(req.request_id, req.command.id, req.command.title, "running", task.started_at))
        self._bus.publish(ResultDone(req.request_id))
        req.finished = True
        if self._unfinished == req.request_id:
            self._unfinished = None
        self._bus.publish(RequestFinished(req.request_id))
        self._requests.pop(req.request_id, None)
        self._task_requests[req.request_id] = req

    def task_line(self, task_id: str, line: str, shown: bool) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            req = self._task_requests.get(task_id)
            if task is None:
                return
            task.lines.append(line)
            del task.lines[:-TASK_LINES]
            self._bus.publish(ResultShow(task_id, line))
            if req is not None:
                req.segments = [Segment(None, "\n".join(task.lines) + "\n")]
                self._update(req, answer=Answer(tuple(req.segments)))

    def task_ended(self, task_id: str, status: str, code: str | None) -> None:
        with self._lock:
            task = self._tasks.pop(task_id, None)
            req = self._task_requests.pop(task_id, None)
            if task is None:
                return
            phase = {"done": "done", "error": "error", "interrupted": "interrupted"}[status]
            self._bus.publish(TaskState(task_id, task.command.id, task.command.title, phase, task.started_at, code))  # type: ignore[arg-type]
            if status == "error" and code is not None:
                self._bus.publish(ResultSay(task_id, standard=code, deferred=True))  # type: ignore[arg-type]
                self._bus.publish(ResultError(task_id, code))
            if req is not None:
                req.error = code
                self._finish_entry(
                    req, status, stopped_at="script" if status == "interrupted" else None, error=code
                )

    # --- history ------------------------------------------------------------------------------------

    def _begin(self, req: _Req) -> None:
        if not req.record:
            return
        try:
            self.history.begin(
                req.request_id,
                HistoryHead(
                    t=self._now(),
                    source=req.source,  # type: ignore[arg-type]
                    command_id=req.command.id,
                    title=req.command.title,
                    phrase=None,
                    data=RequestData(req.data.text, req.data.language) if req.data and req.data.text else None,
                    context=req.command.action_type.startswith("llm."),
                    repeats=req.repeats,
                    background=req.background,
                ),
            )
        except Exception:  # noqa: BLE001 - history never breaks answers
            log.exception("history begin failed")

    def _update(self, req: _Req, **fields: Any) -> None:
        if req.record and not req.closed:
            try:
                self.history.update(req.request_id, **fields)
            except Exception:  # noqa: BLE001
                log.exception("history update failed")

    def _finish_entry(self, req: _Req, status: str, *, stopped_at: RequestStage | None = None, error: str | None = None) -> None:
        if req.closed:
            return
        req.closed = True
        if not req.record:
            return
        try:
            self.history.finish(req.request_id, status, stopped_at, ErrorInfo(error) if error else None)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001
            log.exception("history finish failed")

    # --- the sounding answer ------------------------------------------------------------------------

    def _sounding_snapshot(self) -> HistoryEntry | None:
        """The unfinished answer already audible, held in memory whatever the history settings."""
        req = self._requests.get(self._unfinished) if self._unfinished else None
        if req is None or not req.speech_started or req.speech_done:
            return None
        return HistoryEntry(
            id=self._entry_id(req.request_id),
            request_id=req.request_id,
            t=self._now(),
            source=req.source,  # type: ignore[arg-type]
            command_id=req.command.id,
            title=req.command.title,
            phrase=None,
            data=RequestData(req.data.text, req.data.language) if req.data and req.data.text else None,
            answer=Answer(tuple(req.segments)),
            status=None,
            complete=req.complete,
            context=req.command.action_type.startswith("llm."),
            repeats=req.repeats,
        )

    def _entry_id(self, request_id: str) -> str:
        lookup = getattr(self.history, "entry_id", None)
        if callable(lookup):
            found = lookup(request_id)
            if found:
                return str(found)
        return request_id


def _append_segment(segments: list[Segment], language: str | None, text: str) -> None:
    if segments and segments[-1].language == language:
        segments[-1] = replace(segments[-1], text=segments[-1].text + text)
    else:
        segments.append(Segment(language, text))

