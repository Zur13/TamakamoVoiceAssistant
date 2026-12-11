# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Action types and the execution contract (architecture 5.2, D16, D17, D28, ARC-16, ARC-17).

The execution contract is versioned as ``API_VERSIONS["actions"]``. Built-in actions and scripts get
the same input (``ActionCall`` and ``ActionContext``) and emit the same stream of ``ActionEvent``.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tamakamo.contracts.common import CancelToken, RequestData
from tamakamo.contracts.descriptors import ActionTypeInfo, CommandTemplate
from tamakamo.contracts.history import HistoryEntry

PrecheckCode = Literal["busy", "no_previous", "context_too_long"]


@dataclass(frozen=True, slots=True)
class ActionCall:
    """One action run. ``action_type`` selects the type when a source serves several.

    ``params`` is the command's ``action.params``; unknown fields are ignored (LLM-13).
    """

    action_type: str
    command_id: str
    params: Mapping[str, Any] = field(default_factory=dict)
    data: RequestData | None = None


class ActionContext(Protocol):
    """What an action may read besides its call (ARC-17)."""

    ui_language: str
    cancel: CancelToken
    """Fires on stop for every action, and on replacement only for ``on_replace: cancel``."""
    current_answer: HistoryEntry | None
    """The sounding answer of any command, held by ``RequestTracker``; a sounding "repeat" gives the
    exchange it repeated."""

    def history(self, n: int, before: str | None = None) -> list[HistoryEntry]:
        """Context (``llm.*``) exchanges only (HIS-4), oldest first."""
        ...

    def explain_source(self) -> HistoryEntry | None:
        """HIS-4: the exchange "explain more" explains when nothing sounds."""
        ...


# --- the action stream ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ActionSay:
    """Text to speak in ``language`` (None: no voice; shown only)."""

    text: str
    language: str | None


@dataclass(frozen=True, slots=True)
class ActionShow:
    text: str


@dataclass(frozen=True, slots=True)
class ActionDone:
    """The action finished. A background ``script.run`` reports it once its process has started."""


@dataclass(frozen=True, slots=True)
class ActionError:
    """The action failed; ``commands`` publishes ``result.say {standard: code}``."""

    code: str
    message: str = ""


ActionEvent = ActionSay | ActionShow | ActionDone | ActionError
"""A stream ends after ``ActionDone`` or ``ActionError``, or when ``ctx.cancel`` fires; after
cancellation later ``say`` and ``error`` items are neither published nor voiced."""


class ActionType(Protocol):
    """A built-in type, run in process."""

    id: str

    def precheck(self, call: ActionCall, ctx: ActionContext) -> PrecheckCode | None:
        """Runs before replacement, with the same context as ``run``."""
        ...

    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]: ...


class ActionTypeSource(Protocol):
    """A source of action types for the registry (ARC-16). v1: the built-in set only."""

    def types(self) -> list[ActionTypeInfo]: ...

    def templates(self) -> list[CommandTemplate]: ...

    def precheck(self, call: ActionCall, ctx: ActionContext) -> PrecheckCode | None: ...

    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]: ...


# --- admin ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskInfo:
    """A running background task (CMD-26). ``task_id`` is the request id of its start."""

    task_id: str
    command_id: str
    title: str
    started_at: str
    output: tuple[str, ...] = ()


class CommandsAdmin(Protocol):
    """commands -> ui. Commands, scripts and phrase checks are added at stages 3 and 4."""

    def tasks(self) -> list[TaskInfo]: ...

    def stop_task(self, task_id: str) -> None:
        """Its Stop button: kills the process tree; the entry closes ``interrupted`` at ``script``."""
        ...


# --- the Commands page (CMD-1 ... CMD-4, CMD-6, CMD-7, CMD-17) ----------------------------------------


@dataclass(frozen=True, slots=True)
class PhraseFinding:
    """A phrase rule result (CMD-3): ``level`` ``error`` refuses the save, ``warning`` only warns. Codes:
    ``unknown_words``, ``duplicate``, ``prefix``, ``reserved``, ``repeated``, ``similar``, ``similar_word``,
    ``single_word``, ``single_word_risky``."""

    phrase: str
    level: str
    code: str
    other_command: str | None = None
    other_phrase: str | None = None
    similarity: float | None = None
    words: tuple[str, ...] = ()
    strong: bool = False


@dataclass(frozen=True, slots=True)
class CommandSaveResult:
    """``needs_confirmation``: ``too_many`` (over 100 enabled commands, CMD-1) or ``replace_phrases``
    (restoring built-ins replaces the user's own phrases, CMD-17)."""

    ok: bool
    command_id: str | None = None
    errors: tuple[str, ...] = ()
    findings: tuple[PhraseFinding, ...] = ()
    needs_confirmation: str | None = None
    detail: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PhraseMatch:
    """Text or voice test (CMD-4): the command a phrase belongs to, and the nearest phrase of another
    command with its similarity."""

    command_id: str | None
    phrase: str | None
    exact: bool
    nearest_command: str | None = None
    nearest_phrase: str | None = None
    nearest_similarity: float | None = None


class CommandsEditor(Protocol):
    """commands -> ui: the Commands page. Records are the mappings of ``commands.yaml``; every save is
    validated as a whole file and publishes ``commands.changed`` (the recogniser reloads its phrases)."""

    def listing(self) -> Mapping[str, Any]:
        """``language``, ``commands`` (each with ``record``, ``ready``, ``single_word``), ``enabled``,
        ``phrases``, ``trap_words`` (the language has a trap-word list, CMD-24)."""
        ...

    def check(self, record: Mapping[str, Any]) -> tuple[list[str], list[PhraseFinding]]: ...

    def save(self, record: Mapping[str, Any], original_id: str | None, allow_many: bool = False) -> CommandSaveResult: ...

    def delete(self, command_id: str) -> bool: ...

    def set_enabled(self, command_id: str, enabled: bool, allow_many: bool = False) -> CommandSaveResult: ...

    def restore_builtins(self, replace_phrases: bool) -> CommandSaveResult: ...

    def match(self, text: str, matched_command: str | None = None) -> PhraseMatch: ...

    def suggestion_source(self, record: Mapping[str, Any]) -> tuple[str, list[str]]:
        """LNG-11: (language, texts) the LLM translates into phrases of the command language: the
        record's English phrases, the shipped English phrases of a built-in command, English phrases from
        the translate templates, or else its title."""
        ...

    def translate_drafts(self, source: str, target: str, reverse: bool, explain: bool) -> list[dict[str, Any]]:
        """CMD-6: one or two command records from the command language's templates; phrases empty when
        no template fits (manual input)."""
        ...
