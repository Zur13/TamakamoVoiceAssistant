# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""History contracts (architecture 4.5, D19, HIS-1 ... HIS-9)."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from tamakamo.contracts.common import (
    Answer,
    EntryStatus,
    ErrorInfo,
    RequestData,
    RequestSource,
    RequestStage,
)


@dataclass(frozen=True, slots=True)
class HistoryHead:
    """What ``commands`` knows when an exchange opens (``HistoryStore.begin``)."""

    t: str
    source: RequestSource
    command_id: str
    title: str
    phrase: str | None
    data: RequestData | None
    context: bool
    repeats: str | None = None
    background: bool = False


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """One exchange as the history file stores it (one JSON line, format version ``v`` 1).

    ``status`` None: the entry is still open. Field meanings: architecture 4.5.
    """

    id: str
    request_id: str
    t: str
    source: RequestSource
    command_id: str
    title: str
    phrase: str | None
    data: RequestData | None
    answer: Answer | None
    status: EntryStatus | None
    t_answer: str | None = None
    stopped_at: RequestStage | None = None
    error: ErrorInfo | None = None
    complete: bool = False
    context: bool = False
    repeats: str | None = None
    background: bool = False
    repeatable: bool = True
    answer_deleted: bool = False


class HistoryStore(Protocol):
    """history -> commands. All operations are thread-safe."""

    def begin(self, request_id: str, head: HistoryHead) -> None: ...

    def update(self, request_id: str, **fields: Any) -> None:
        """Fields: ``answer``, ``complete``, ``repeatable``, ``stopped_at``."""
        ...

    def finish(
        self,
        request_id: str,
        status: EntryStatus,
        stopped_at: RequestStage | None = None,
        error: ErrorInfo | None = None,
    ) -> None: ...

    def recent(self, n: int, for_context: bool = True, before: str | None = None) -> list[HistoryEntry]:
        """Oldest first. ``for_context``: only exchanges that may serve the LLM context (HIS-4).
        ``before``: only entries older than this entry id."""
        ...

    def last_answer(self, exclude: str | None = None) -> HistoryEntry | None:
        """HIS-6: the exchange "repeat" replays when nothing sounds; ``exclude``: the request id it
        replaces (section 6.9)."""
        ...

    def explain_source(self, exclude: str | None) -> HistoryEntry | None:
        """HIS-4: the latest exchange with answer text after the boundary, any command; a "repeat"
        resolved through ``repeats``; ``exclude``: the request id it replaces."""
        ...


DeletePart = Literal["request", "answer"]


class HistoryAdmin(Protocol):
    """history -> ui. ``ui`` confirms delete, clear and a lowered ``max_entries`` first (SEC-4)."""

    def page(self, before_id: str | None, limit: int = 50) -> list[HistoryEntry]: ...

    def delete(self, entry_id: str, part: DeletePart) -> None: ...

    def clear(self) -> None: ...

    def new_dialog(self) -> None:
        """Context boundary (HIS-8)."""
        ...

    def set_storage(self, enabled: bool, save_to_disk: bool, max_entries: int) -> None: ...

    def search(self, text: str) -> list[HistoryEntry]: ...

    def export(self, entry_ids: list[str]) -> str:
        """Plain text (HIS-8)."""
        ...

    def entry(self, entry_id: str) -> HistoryEntry | None:
        """One stored exchange: the page refreshes a changed message and names what a delete removes."""
        ...

    def boundaries(self) -> list[tuple[str, str | None]]:
        """"New dialogue" boundaries, oldest first: ``(t, id of the first exchange after it)``, None
        if none follows yet; ``page`` returns exchanges only."""
        ...
