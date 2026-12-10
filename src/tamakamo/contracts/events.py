# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Events of the event bus (architecture 5.1). Events carry facts; ports carry calls (D1).

Each event is a frozen dataclass with a class-level ``topic``. Fields are JSON-serialisable values
(see ``tamakamo.contracts.common``). The bus adds the sequence number and the session time ``t`` in its
envelope; an event field holds a time only where the fact itself is a time (``SpeechState.until``).

Delivery rules are in ``docs/contracts/contracts.md``, section "Event delivery".
"""

from dataclasses import dataclass
from typing import ClassVar, Literal

from tamakamo.contracts.common import (
    AbortReason,
    CancelBy,
    RequestData,
    RequestSource,
    RequestStage,
    ResponseCode,
)


@dataclass(frozen=True, slots=True)
class Event:
    """Base class of all events."""

    topic: ClassVar[str] = ""


# --- input ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestReceived(Event):
    """Every open intake ends with exactly one such event. ``command_id`` None: no command found.

    ``aborted`` set: nothing runs. ``speech_after_pause``: speech was heard after the output pause
    stopped the sound (section 6.10, CMD-23).
    """

    topic: ClassVar[str] = "request.received"
    request_id: str
    source: RequestSource
    command_id: str | None
    data: RequestData | None
    aborted: AbortReason | None = None
    speech_after_pause: bool = False


InputPhase = Literal["idle", "command_window", "recording", "processing"]
MicState = Literal["ok", "lost", "busy", "no_signal"]


@dataclass(frozen=True, slots=True)
class InputState(Event):
    """State of voice input. ``processing``: capture closed with a command found.

    ``intake_cue`` is set only with ``processing``: ``output`` plays ``intake_closed`` when True
    (False for a ``stops_all`` command). ``idle`` comes no earlier than ``request.received``.
    """

    topic: ClassVar[str] = "input.state"
    state: InputPhase
    mic: MicState
    paused: bool
    request_id: str | None = None
    intake_cue: bool | None = None


# --- requests -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestCancel(Event):
    """Hard stop. ``request_id`` None: all requests.

    Ends foreground scripts and deferred errors; background tasks continue, except with ``by: exit``.
    Except for ``by: voice`` it clears the output pause, and ``input`` ends an open intake with
    ``aborted: cancel`` (``exit`` on exit).
    """

    topic: ClassVar[str] = "request.cancel"
    by: CancelBy
    request_id: str | None = None


@dataclass(frozen=True, slots=True)
class RequestReplaced(Event):
    """An accepted command replaced this unfinished answer (D17)."""

    topic: ClassVar[str] = "request.replaced"
    request_id: str


@dataclass(frozen=True, slots=True)
class OutputResume(Event):
    """End of the output pause; exactly once per voice ``request.received`` (section 5.1).

    ``rewind``: the request id of an answer to replay from its first sentence; None: resume from the
    start of the interrupted sentence.
    """

    topic: ClassVar[str] = "output.resume"
    request_id: str
    rewind: str | None = None


@dataclass(frozen=True, slots=True)
class RequestStageChanged(Event):
    """A request reached a stage; ``speak`` is set only with ``working``."""

    topic: ClassVar[str] = "request.stage"
    request_id: str
    stage: RequestStage
    speak: bool | None = None


@dataclass(frozen=True, slots=True)
class RequestFinished(Event):
    """Exactly once per command request, when it stops being the unfinished answer."""

    topic: ClassVar[str] = "request.finished"
    request_id: str


TaskPhase = Literal["running", "done", "error", "interrupted"]


@dataclass(frozen=True, slots=True)
class TaskState(Event):
    """A background task started or ended (CMD-26). ``task_id`` is the request id of its start."""

    topic: ClassVar[str] = "task.state"
    task_id: str
    command_id: str
    title: str
    state: TaskPhase
    started_at: str
    code: str | None = None


# --- results --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResultSay(Event):
    """Text to speak, or a standard response.

    Either ``text`` + ``language`` + ``sentence_id`` (shared by the language parts of one sentence;
    ``language`` None: no voice for that text, the speech sink only passes it through the speech-text
    cleaner, section 6.15) or ``standard``. ``deferred``: ``script_failed`` or ``script_timeout`` of a
    muted script or a background task (section 6.6).
    """

    topic: ClassVar[str] = "result.say"
    request_id: str
    text: str | None = None
    language: str | None = None
    sentence_id: int | None = None
    standard: ResponseCode | None = None
    deferred: bool = False


@dataclass(frozen=True, slots=True)
class ResultShow(Event):
    """Text to show, without language tags. A background task uses its ``task_id`` as ``request_id``."""

    topic: ClassVar[str] = "result.show"
    request_id: str
    text: str


@dataclass(frozen=True, slots=True)
class ResultDone(Event):
    topic: ClassVar[str] = "result.done"
    request_id: str
    message: str = ""


@dataclass(frozen=True, slots=True)
class ResultError(Event):
    topic: ClassVar[str] = "result.error"
    request_id: str
    code: str
    message: str = ""


ResultEvent = ResultSay | ResultShow | ResultDone | ResultError


# --- speech ---------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeechState(Event):
    """Voice output state for input (RUN-10, section 6.10).

    ``until``: on an output pause, the session time the sound actually stopped, or the end of the
    ``listening`` cue. While ``wake_masked`` is set, ``input`` ignores detections.
    """

    topic: ClassVar[str] = "speech.state"
    speaking: bool
    until: float | None = None
    wake_masked: bool = False


@dataclass(frozen=True, slots=True)
class SpeechStart(Event):
    topic: ClassVar[str] = "speech.start"
    request_id: str


@dataclass(frozen=True, slots=True)
class SpeechEnd(Event):
    """After every fragment not cut by a pause."""

    topic: ClassVar[str] = "speech.end"
    request_id: str


@dataclass(frozen=True, slots=True)
class SpeechDone(Event):
    """``result.done`` or ``result.error`` received and nothing left to speak; never while paused."""

    topic: ClassVar[str] = "speech.done"
    request_id: str


# --- commands, history, actions, LLM --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CommandsChanged(Event):
    topic: ClassVar[str] = "commands.changed"
    version: int


HistoryChange = Literal["added", "updated", "deleted", "cleared", "boundary"]


@dataclass(frozen=True, slots=True)
class HistoryChanged(Event):
    """``entry_id`` is None on ``cleared`` and ``boundary``."""

    topic: ClassVar[str] = "history.changed"
    change: HistoryChange
    entry_id: str | None = None


@dataclass(frozen=True, slots=True)
class ActionStarted(Event):
    topic: ClassVar[str] = "action.start"
    request_id: str


@dataclass(frozen=True, slots=True)
class ActionSaid(Event):
    """An action emitted ``say``; for the log and timings, without text."""

    topic: ClassVar[str] = "action.say"
    request_id: str


@dataclass(frozen=True, slots=True)
class ActionShown(Event):
    topic: ClassVar[str] = "action.show"
    request_id: str


@dataclass(frozen=True, slots=True)
class ActionFinished(Event):
    topic: ClassVar[str] = "action.done"
    request_id: str


@dataclass(frozen=True, slots=True)
class ActionFailed(Event):
    topic: ClassVar[str] = "action.error"
    request_id: str
    code: str


@dataclass(frozen=True, slots=True)
class LlmFirstToken(Event):
    topic: ClassVar[str] = "llm.first_token"
    request_id: str


# --- components -----------------------------------------------------------------------------------

ComponentPhase = Literal[
    "not_installed",
    "queued",
    "downloading",
    "paused",
    "verifying",
    "extracting",
    "installed",
    "damaged",
    "outdated",
]


@dataclass(frozen=True, slots=True)
class ComponentProgress(Event):
    topic: ClassVar[str] = "component.progress"
    component_id: str
    done_bytes: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class ComponentStateChanged(Event):
    """A component changed state (DL-6). ``reason``: the error code after a failed step."""

    topic: ClassVar[str] = "component.state"
    component_id: str
    state: ComponentPhase
    reason: str | None = None


# --- application and platform ---------------------------------------------------------------------

AppPhase = Literal[
    "not_configured",
    "idle",
    "command_window",
    "recording",
    "processing",
    "speaking",
    "paused",
    "error",
    "mic_busy",
    "no_signal",
]


@dataclass(frozen=True, slots=True)
class AppState(Event):
    """Application state (section 7, RUN-1); ``cause`` with ``error``."""

    topic: ClassVar[str] = "app.state"
    state: AppPhase
    cause: str | None = None


PlatformAction = Literal["stop", "pause_listening", "open_main", "open_settings", "exit"]


@dataclass(frozen=True, slots=True)
class PlatformCommand(Event):
    topic: ClassVar[str] = "platform.command"
    action: PlatformAction
    by: Literal["key", "tray"]


@dataclass(frozen=True, slots=True)
class PowerState(Event):
    topic: ClassVar[str] = "power.state"
    state: Literal["suspend", "resume"]


@dataclass(frozen=True, slots=True)
class SettingsChanged(Event):
    """Published by ``core`` after a valid settings file is applied. ``keys``: changed dotted paths."""

    topic: ClassVar[str] = "settings.changed"
    keys: tuple[str, ...]
    version: int


@dataclass(frozen=True, slots=True)
class AudioDevicesChanged(Event):
    """After PortAudio re-initialisation and the reopening of the streams (section 5.2)."""

    topic: ClassVar[str] = "audio.devices_changed"
    direction: Literal["input", "output"]
    """Named ``kind`` in architecture 5.1; renamed because log records use ``kind`` for the topic."""
    default_changed: bool


EVENT_TYPES: dict[str, type[Event]] = {
    cls.topic: cls
    for cls in (
        RequestReceived,
        InputState,
        RequestCancel,
        RequestReplaced,
        OutputResume,
        RequestStageChanged,
        RequestFinished,
        TaskState,
        ResultSay,
        ResultShow,
        ResultDone,
        ResultError,
        SpeechState,
        SpeechStart,
        SpeechEnd,
        SpeechDone,
        CommandsChanged,
        HistoryChanged,
        ActionStarted,
        ActionSaid,
        ActionShown,
        ActionFinished,
        ActionFailed,
        LlmFirstToken,
        ComponentProgress,
        ComponentStateChanged,
        AppState,
        PlatformCommand,
        PowerState,
        SettingsChanged,
        AudioDevicesChanged,
    )
}
"""Every event type by topic."""
