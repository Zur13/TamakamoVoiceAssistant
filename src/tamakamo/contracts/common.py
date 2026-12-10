# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Value objects and small ports shared by several contract areas.

All value objects are frozen dataclasses whose fields are ``str``, ``int``, ``float``, ``bool``,
``None``, tuples or other contract value objects, so they serialise to JSON without loss (D2).
Times named ``t``, ``until`` or ``*_time`` are session times (see ``Clock``); times named
``*_at`` are UTC ISO 8601 strings.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

# --- enumerations used across areas ---------------------------------------------------------------

RequestSource = Literal["voice", "text"]
AbortReason = Literal["pause", "mic", "cancel", "exit", "error"]
DataEvidence = Literal["vad", "level"]
"""Hard evidence (``vad``) or weak evidence (``level``) that data followed the command (section 6.5)."""
DataMode = Literal["none", "optional", "required"]
RequestStage = Literal["working", "llm", "script", "synthesis", "playback"]
EntryStatus = Literal["done", "interrupted", "error"]
CancelBy = Literal["voice", "key", "ui", "exit"]

ResponseCode = Literal[
    "not_recognized",
    "busy",
    "no_data",
    "recognition_failed",
    "not_ready",
    "no_previous",
    "context_too_long",
    "llm_unavailable",
    "llm_timeout",
    "llm_empty",
    "script_failed",
    "script_timeout",
    "failed",
    "stopped",
    "not_spoken",
]
"""Standard response codes (requirements section 9, architecture 4.6)."""


# --- clock and cancellation -----------------------------------------------------------------------


class Clock(Protocol):
    """Session clock: seconds since session start on the monotonic clock (``time.monotonic``).

    Every contract time that is not a wall-clock string uses this clock: log ``t``, ``speech.state``
    ``until``, ``AudioBlock.device_time``, ``PipelineAudio.position_at``. It never goes backwards and
    ignores changes of the wall clock.
    """

    def now(self) -> float: ...


class CancelToken(Protocol):
    """Cancellation of one request or action, set by stop or replacement (D17, ARC-17).

    Thread-safe. Once set it stays set. Callbacks run once, on the thread that cancels, or at once on
    the registering thread if the token is already cancelled; they must not block.
    """

    @property
    def cancelled(self) -> bool: ...

    def wait(self, timeout: float | None = None) -> bool:
        """Block until cancelled or the timeout ends; return ``cancelled``."""
        ...

    def on_cancel(self, callback: Callable[[], None]) -> None: ...


# --- request data and answers ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestData:
    """The data spoken or typed after a command.

    ``language`` is the app's own language key (the BCP 47 primary subtag, for example ``en``).
    ``error`` is the data recogniser's failure code, set instead of text.
    History keeps only ``text`` and ``language``.
    """

    text: str
    language: str | None
    evidence: DataEvidence | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Segment:
    """One language part of an answer. ``language`` None: no voice can speak it; shown, never spoken."""

    language: str | None
    text: str


@dataclass(frozen=True, slots=True)
class Answer:
    """An answer: text segments, or a standard response code instead of text. Never language tags."""

    segments: tuple[Segment, ...] = ()
    standard: ResponseCode | None = None


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """An error stored with a history entry; the explanation goes only to the page and the log."""

    code: str


@dataclass(frozen=True, slots=True)
class DeviceStatus:
    """An audio device in use (section 6.12, D31).

    ``name`` is the full endpoint name; ``follows_default``: the setting is ``auto``;
    ``missing`` (output only): the chosen device is absent and the Windows default plays.
    """

    name: str
    follows_default: bool
    missing: bool = False
