# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The exchange store: ``history.jsonl`` plus the in-memory state (architecture 4.5, D19, HIS-1 ... HIS-9).

``HistoryFile`` implements both ``HistoryStore`` (for ``commands``) and ``HistoryAdmin`` (for ``ui``).

**Memory.** Exchanges and "New dialogue" boundaries in one list ordered by command time ``t`` (ties keep
the order they arrived in). Open entries (``status`` None) live only here: the current request, muted
scripts and background tasks. ``max_entries`` counts closed exchanges; open ones count once closed.

**File.** An exchange is appended when it closes, a boundary when it is set. Delete, clear and the limit
rewrite the file through a temporary file and an atomic replace. Each stored item remembers whether it
belongs in the file (``persist``: read from it, or closed while ``save_to_disk`` was on), and a rewrite
writes exactly those items plus the kept lines of other format versions, so in-memory-only exchanges
never reach the disk and unparsable lines are dropped.

**File failures** never break answers: the store keeps working in memory and ``write_error`` holds a
short code (``read: PermissionError`` …) until a later write succeeds; that write rewrites the whole
file, so nothing is lost. A file that could not be read at start is read again before anything is written
to it, and its exchanges are merged in first, so an unreadable file is never overwritten with less.

All operations run under one lock; events are published under it, so their order is the order of the
changes. Nothing here logs request or answer text (SEC-3, HIS-7).
"""

import bisect
import codecs
import dataclasses
import itertools
import logging
import os
import secrets
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tamakamo.contracts.common import Answer, EntryStatus, ErrorInfo, RequestData, RequestStage
from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import HistoryChange, HistoryChanged
from tamakamo.contracts.history import DeletePart, HistoryEntry, HistoryHead
from tamakamo.core.files import atomic_write_text
from tamakamo.history.lines import (
    STAGES,
    STATUSES,
    Boundary,
    Foreign,
    LineError,
    answer_text,
    boundary_record,
    dump_line,
    entry_record,
    has_text,
    parse_line,
    time_key,
    utc_now,
)

log = logging.getLogger(__name__)

UPDATE_FIELDS = frozenset({"answer", "complete", "repeatable", "stopped_at"})
"""Fields ``HistoryStore.update`` accepts."""

SOUNDED_STAGES = frozenset({"synthesis", "playback"})
"""An interrupted exchange counts as answered only if it reached one of these with ``complete``."""

DEFAULT_MAX_ENTRIES = 1000


@dataclass(eq=False, slots=True)
class _Item:
    """An exchange (``entry`` set) or a "New dialogue" boundary (``entry`` None) in memory."""

    seq: int
    key: float
    t: str
    entry: HistoryEntry | None
    persist: bool = False

    @property
    def is_boundary(self) -> bool:
        return self.entry is None

    @property
    def is_open(self) -> bool:
        return self.entry is not None and self.entry.status is None


def _order(item: _Item) -> tuple[float, int]:
    return (item.key, item.seq)


def _check_limit(max_entries: int) -> None:
    if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
        raise ValueError("max_entries must be a whole number of at least 1")


# --- the table of architecture 4.5 ----------------------------------------------------------------


def _answered(entry: HistoryEntry) -> bool:
    """Closed with its whole answer text: done, or interrupted at synthesis or playback, ``complete``."""
    if entry.status is None or entry.status == "error" or entry.error is not None:
        return False
    if entry.answer_deleted or entry.background or not entry.complete or not has_text(entry.answer):
        return False
    return entry.status == "done" or (entry.status == "interrupted" and entry.stopped_at in SOUNDED_STAGES)


def serves_context(entry: HistoryEntry) -> bool:
    """The "LLM context" column: only ``llm.*`` exchanges (``context``) with their whole answer."""
    return entry.context and _answered(entry)


def serves_repeat(entry: HistoryEntry) -> bool:
    """The "Repeat" column: any command's exchange with its whole answer that may be replayed."""
    return entry.repeatable and _answered(entry)


def can_explain(entry: HistoryEntry) -> bool:
    """An exchange "explain more" may explain: any answer text, even incomplete; never a background task."""
    return not entry.background and not entry.answer_deleted and has_text(entry.answer)


class HistoryFile:
    """``HistoryStore`` and ``HistoryAdmin`` on a JSON Lines file (architecture 4.5).

    ``now`` returns the wall clock as UTC ISO 8601 (``2026-12-07T09:42:30Z``); it stamps ``t_answer``
    and boundaries. ``enabled``, ``save_to_disk`` and ``max_entries`` are the ``history`` settings;
    change them with ``set_storage``. The file is read here, at construction.
    """

    def __init__(
        self,
        path: Path,
        bus: EventBus | None = None,
        *,
        now: Callable[[], str] = utc_now,
        enabled: bool = True,
        save_to_disk: bool = True,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        _check_limit(max_entries)
        self._path = Path(path)
        self._bus = bus
        self._now = now
        self._lock = threading.Lock()
        self._enabled = enabled
        self._save = save_to_disk
        self._max = max_entries
        self._items: list[_Item] = []
        self._by_id: dict[str, _Item] = {}
        self._open: dict[str, _Item] = {}  # by request id
        self._foreign: list[str] = []  # lines of other versions or kinds, kept verbatim
        self._seq = itertools.count()
        self._loaded = False  # the file has been read (or does not exist)
        self._synced = True  # the file holds every persisted item; False after a failed write
        self._file_stale = False  # the file holds exchanges trimmed from memory while saving was off
        self._error: str | None = None
        self._closed = False
        with self._lock:
            self._load_at_start()

    # --- state ------------------------------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def save_to_disk(self) -> bool:
        return self._save

    @property
    def max_entries(self) -> int:
        return self._max

    @property
    def write_error(self) -> str | None:
        """None while the file works; else ``"<read|write>: <exception type>"`` (warning state).

        History then keeps working in memory; the next successful write clears it.
        """
        with self._lock:
            return self._error

    @property
    def count(self) -> int:
        """Stored closed exchanges: what ``max_entries`` limits (for the SEC-4 confirmation)."""
        with self._lock:
            return sum(1 for item in self._items if item.entry is not None and item.entry.status is not None)

    # --- HistoryStore -----------------------------------------------------------------------------

    def begin(self, request_id: str, head: HistoryHead) -> None:
        with self._lock:
            if not self._enabled or self._closed:
                return
            if request_id in self._open:
                log.warning("history: begin for already open request %s ignored", request_id)
                return
            t = head.t
            key = time_key(t)
            if key is None:
                log.warning("history: request %s has no valid command time; the current time is used", request_id)
                t = self._now()
                key = self._key_now(t)
            entry = HistoryEntry(
                id=self._new_id(),
                request_id=request_id,
                t=t,
                source=head.source,
                command_id=head.command_id,
                title=head.title,
                phrase=head.phrase,
                data=None if head.data is None else RequestData(text=head.data.text, language=head.data.language),
                answer=None,
                status=None,
                context=head.context,
                repeats=head.repeats,
                background=head.background,
                repeatable=not head.background,
            )
            item = _Item(next(self._seq), key, t, entry)
            self._insert(item)
            self._open[request_id] = item
            self._publish("added", entry.id)

    def update(self, request_id: str, **fields: Any) -> None:
        """Fields: ``answer`` (the whole answer so far), ``complete``, ``repeatable``, ``stopped_at``.

        Ignored for a request without an open entry (never begun, cleared, disabled or finished).
        """
        unknown = set(fields) - UPDATE_FIELDS
        if unknown:
            raise TypeError(f"unknown history fields: {', '.join(sorted(unknown))}")
        changes: dict[str, Any] = {}
        if "answer" in fields:
            answer = fields["answer"]
            if answer is not None and not isinstance(answer, Answer):
                raise TypeError("answer must be an Answer or None")
            changes["answer"] = answer
        for flag in ("complete", "repeatable"):
            if flag in fields:
                if not isinstance(fields[flag], bool):
                    raise TypeError(f"{flag} must be a bool")
                changes[flag] = fields[flag]
        if "stopped_at" in fields:
            if fields["stopped_at"] is not None and fields["stopped_at"] not in STAGES:
                raise ValueError("unknown request stage")
            changes["stopped_at"] = fields["stopped_at"]
        with self._lock:
            item = self._open.get(request_id)
            if item is None or item.entry is None:
                return
            if item.entry.background:
                changes.pop("repeatable", None)  # a background task is never replayed
            entry = dataclasses.replace(item.entry, **changes)
            if entry == item.entry:
                return
            item.entry = entry
            self._publish("updated", entry.id)

    def finish(
        self,
        request_id: str,
        status: EntryStatus,
        stopped_at: RequestStage | None = None,
        error: ErrorInfo | None = None,
    ) -> None:
        """Close the entry and append it to the file.

        With ``interrupted`` and no ``stopped_at``, the stage from ``update`` is kept, else ``script`` for
        a background task and ``working`` otherwise; other statuses keep no stage. ``complete`` is
        always false with an error.
        """
        if status not in STATUSES:
            raise ValueError("unknown entry status")
        if stopped_at is not None and stopped_at not in STAGES:
            raise ValueError("unknown request stage")
        if error is not None and not isinstance(error, ErrorInfo):
            raise TypeError("error must be an ErrorInfo or None")
        with self._lock:
            item = self._open.pop(request_id, None)
            if item is None:
                return
            self._close_item(item, status, stopped_at, error)

    def recent(self, n: int, for_context: bool = True, before: str | None = None) -> list[HistoryEntry]:
        """The last ``n`` closed exchanges, oldest first, older than entry ``before`` if given.

        ``for_context``: only the "LLM context" column of architecture 4.5, after the latest "New
        dialogue" boundary. Without it: every closed exchange, boundaries ignored. Empty when history is
        off (HIS-3) or ``before`` is not stored.
        """
        with self._lock:
            if not self._enabled or n <= 0:
                return []
            stop = len(self._items)
            if before is not None:
                found = self._index_of(before)
                if found is None:
                    return []
                stop = found
            start = self._dialog_start() if for_context else 0
            out: list[HistoryEntry] = []
            for item in reversed(self._items[start:stop]):
                entry = item.entry
                if entry is None or entry.status is None:
                    continue
                if for_context and not serves_context(entry):
                    continue
                out.append(entry)
                if len(out) == n:
                    break
            out.reverse()
            return out

    def last_answer(self, exclude: str | None = None) -> HistoryEntry | None:
        """HIS-6: the latest exchange of the "Repeat" column, any command, before or after a boundary.

        ``exclude``: the request id "repeat" would replace (architecture 6.9; not in the contract).
        """
        with self._lock:
            if not self._enabled:
                return None
            for item in reversed(self._items):
                entry = item.entry
                if entry is None or (exclude is not None and entry.request_id == exclude):
                    continue
                if serves_repeat(entry):
                    return entry
            return None

    def explain_source(self, exclude: str | None) -> HistoryEntry | None:
        """HIS-4: the latest exchange with answer text after the latest boundary, any command.

        A "repeat" stands for the exchange it repeated (``repeats``), which is returned, or skipped if it
        has no answer text, even if it lies before the boundary; a "repeat" whose exchange is no longer
        stored stands for itself. Background tasks and deleted answers are skipped; incomplete answers
        and open entries count with the text they have. ``exclude``: the request id it would replace.
        """
        with self._lock:
            if not self._enabled:
                return None
            for item in reversed(self._items[self._dialog_start() :]):
                entry = item.entry
                if entry is None or entry.background:
                    continue
                if exclude is not None and entry.request_id == exclude:
                    continue
                if entry.repeats is not None:
                    target = self._repeated(entry)
                    if target is not None:
                        if target.request_id != exclude and can_explain(target):
                            return target
                        continue
                if can_explain(entry):
                    return entry
            return None

    # --- HistoryAdmin -----------------------------------------------------------------------------

    def page(self, before_id: str | None, limit: int = 50) -> list[HistoryEntry]:
        """The newest ``limit`` exchanges older than ``before_id`` (all if None), oldest first.

        Open entries are included; boundaries are not (see ``boundaries``).
        """
        with self._lock:
            if limit <= 0:
                return []
            exchanges = [item.entry for item in self._items if item.entry is not None]
            if before_id is not None:
                stop = next((k for k, entry in enumerate(exchanges) if entry.id == before_id), None)
                if stop is None:
                    return []
                exchanges = exchanges[:stop]
            return exchanges[-limit:]

    def delete(self, entry_id: str, part: DeletePart) -> None:
        """``request``: the whole exchange; ``answer``: keeps the request marked ``answer_deleted``.

        An open entry is not deleted (only ``clear`` drops it); an unknown id is ignored.
        """
        if part not in ("request", "answer"):
            raise ValueError("part must be 'request' or 'answer'")
        with self._lock:
            item = self._by_id.get(entry_id)
            if item is None or item.entry is None or item.is_open:
                log.info("history: delete of %s ignored (not a closed exchange)", entry_id)
                return
            change: HistoryChange
            if part == "request":
                self._items.remove(item)
                del self._by_id[entry_id]
                change = "deleted"
            else:
                entry = item.entry
                deleted = dataclasses.replace(
                    entry, answer=None, answer_deleted=True, context=False, repeatable=False
                )
                if deleted == entry:
                    return
                item.entry = deleted
                change = "updated"
            if item.persist:
                self._sync()
            self._publish(change, entry_id)

    def clear(self) -> None:
        """Drop everything, open entries included: their later ``update`` and ``finish`` are ignored.

        The file is replaced by an empty one, or deleted while ``save_to_disk`` is off.
        """
        with self._lock:
            self._items.clear()
            self._by_id.clear()
            self._open.clear()
            self._foreign.clear()
            self._loaded = True  # whatever could not be read is to go too
            self._file_stale = False
            self._sync()
            self._publish("cleared")

    def new_dialog(self) -> None:
        """Context boundary (HIS-8). Nothing to separate (no exchange yet, or a boundary is latest),
        or history off: no change."""
        with self._lock:
            if not self._enabled or not self._items or self._items[-1].is_boundary:
                return
            t = self._now()
            item = _Item(next(self._seq), self._key_now(t), t, None, persist=self._save)
            self._insert(item)
            self._publish("boundary")
            self._store_closed(item)

    def set_storage(self, enabled: bool, save_to_disk: bool, max_entries: int) -> None:
        """Apply the ``history`` settings at once.

        Turning ``enabled`` off drops the open entries (nothing more is recorded); a lowered
        ``max_entries`` trims memory and the file now. With ``save_to_disk`` off the file is left as it
        is; switched on again, it is brought to the limit and later exchanges are appended.
        """
        _check_limit(max_entries)
        with self._lock:
            if self._enabled and not enabled:
                for item in sorted(self._open.values(), key=_order):
                    self._remove(item)
                    if item.entry is not None:
                        self._publish("deleted", item.entry.id)
                self._open.clear()
            self._enabled = enabled
            self._save = save_to_disk
            self._max = max_entries
            removed = self._trim()
            self._publish_removed(removed)
            trimmed_file = any(item.persist for item in removed)
            if self._save:
                if trimmed_file or self._file_stale or not self._synced:
                    self._sync()
            else:
                if trimmed_file:
                    self._file_stale = True
                if not self._synced:
                    self._sync()

    def search(self, text: str) -> list[HistoryEntry]:
        """Exchanges whose title, phrase, data or answer text contains ``text`` (any case), oldest first."""
        needle = text.strip().casefold()
        if not needle:
            return []
        with self._lock:
            return [
                item.entry
                for item in self._items
                if item.entry is not None and needle in _searchable(item.entry)
            ]

    def export(self, entry_ids: list[str]) -> str:
        """Plain text of the chosen exchanges in history order (HIS-8); unknown ids are ignored.

        Per exchange: ``[t] title: data`` and ``[t_answer] answer [marks]``, a blank line between
        exchanges. Marks are format codes, not interface text: a standard response code,
        ``interrupted: <stage>``, ``error: <code>``, ``answer_deleted``, ``open`` or ``running``.
        """
        wanted = set(entry_ids)
        with self._lock:
            chosen = [item.entry for item in self._items if item.entry is not None and item.entry.id in wanted]
        return "\n".join(_export_block(entry) for entry in chosen)

    # --- extra queries and shutdown ---------------------------------------------------------------

    def entry(self, entry_id: str) -> HistoryEntry | None:
        """One stored exchange by id (for the delete confirmation, SEC-4)."""
        with self._lock:
            item = self._by_id.get(entry_id)
            return None if item is None else item.entry

    def entry_id(self, request_id: str) -> str | None:
        """Id of the open entry of a request: the sounding answer's ``repeats`` target (section 6.9)."""
        with self._lock:
            item = self._open.get(request_id)
            return None if item is None or item.entry is None else item.entry.id

    def boundaries(self) -> list[tuple[str, str | None]]:
        """The "New dialogue" boundaries, oldest first: ``(t, id of the first exchange after it)``,
        None if none follows yet. ``page`` cannot carry them (see the contract note in the report)."""
        with self._lock:
            out: list[tuple[str, str | None]] = []
            following: str | None = None
            for item in reversed(self._items):
                if item.entry is not None:
                    following = item.entry.id
                else:
                    out.append((item.t, following))
            out.reverse()
            return out

    def close(self) -> None:
        """Normal exit: close the open entries as ``interrupted`` (background tasks at ``script``,
        others at their latest stage) and write what is pending. Later ``begin`` calls are ignored."""
        with self._lock:
            if self._closed:
                return
            for item in sorted(self._open.values(), key=_order):
                self._close_item(item, "interrupted", None, None)
            self._open.clear()
            self._closed = True
            if not self._synced:
                self._sync()

    # --- memory -----------------------------------------------------------------------------------

    def _new_id(self) -> str:
        while True:
            candidate = secrets.token_hex(4)
            if candidate not in self._by_id:
                return candidate

    def _key_now(self, t: str) -> float:
        key = time_key(t)
        if key is not None:
            return key
        return self._items[-1].key if self._items else 0.0

    def _insert(self, item: _Item) -> None:
        bisect.insort_right(self._items, item, key=_order)
        if item.entry is not None:
            self._by_id[item.entry.id] = item

    def _remove(self, item: _Item) -> None:
        self._items.remove(item)
        if item.entry is not None:
            self._by_id.pop(item.entry.id, None)

    def _index_of(self, entry_id: str) -> int | None:
        item = self._by_id.get(entry_id)
        return None if item is None else self._items.index(item)

    def _dialog_start(self) -> int:
        """Index of the first item after the latest boundary (0 without one)."""
        for index in range(len(self._items) - 1, -1, -1):
            if self._items[index].is_boundary:
                return index + 1
        return 0

    def _repeated(self, entry: HistoryEntry) -> HistoryEntry | None:
        """The exchange a "repeat" stands for, through ``repeats``; None if it is no longer stored."""
        seen = {entry.id}
        target = entry
        while target.repeats is not None:
            item = self._by_id.get(target.repeats)
            if item is None or item.entry is None or item.entry.id in seen:
                return None
            target = item.entry
            seen.add(target.id)
        return target

    def _close_item(
        self, item: _Item, status: EntryStatus, stopped_at: RequestStage | None, error: ErrorInfo | None
    ) -> None:
        entry = item.entry
        assert entry is not None
        stage: RequestStage | None = None
        if status == "interrupted":
            stage = stopped_at or entry.stopped_at or ("script" if entry.background else "working")
        item.entry = dataclasses.replace(
            entry,
            status=status,
            t_answer=self._now(),
            stopped_at=stage,
            error=error,
            complete=entry.complete and status != "error" and error is None,
            repeatable=entry.repeatable and not entry.background,
        )
        item.persist = self._save
        self._publish("updated", entry.id)
        self._store_closed(item)

    def _trim(self) -> list[_Item]:
        """Drop the oldest closed exchanges over ``max_entries`` and the boundaries left in front."""
        closed = [item for item in self._items if item.entry is not None and item.entry.status is not None]
        excess = len(closed) - self._max
        if excess <= 0:
            return []
        removed = closed[:excess]
        gone = set(map(id, removed))
        self._items = [item for item in self._items if id(item) not in gone]
        for item in removed:
            if item.entry is not None:
                self._by_id.pop(item.entry.id, None)
        self._drop_leading_boundaries()
        return removed

    def _drop_leading_boundaries(self) -> None:
        start = 0
        while start < len(self._items) and self._items[start].is_boundary:
            start += 1
        if start:
            del self._items[:start]

    def _merge(self, records: Iterable[HistoryEntry | Boundary]) -> list[str]:
        """Add items read from the file; returns the ids of the exchanges added."""
        added: list[str] = []
        for record in records:
            if isinstance(record, Boundary):
                self._insert(_Item(next(self._seq), time_key(record.t) or 0.0, record.t, None, persist=True))
            elif record.status is not None and record.id not in self._by_id:
                self._insert(_Item(next(self._seq), time_key(record.t) or 0.0, record.t, record, persist=True))
                added.append(record.id)
        return added

    # --- file -------------------------------------------------------------------------------------

    def _load_at_start(self) -> None:
        parsed = self._read_file()
        if parsed is None:
            return
        records, self._foreign = parsed
        self._merge(records)
        self._drop_leading_boundaries()
        removed = self._trim()
        if self._save and any(item.persist for item in removed):
            self._sync()

    def _read_file(self) -> tuple[list[HistoryEntry | Boundary], list[str]] | None:
        """Parse the file; None if it cannot be read (``write_error`` set). Sets ``_loaded`` otherwise."""
        try:
            raw = self._path.read_bytes()
        except FileNotFoundError:
            self._loaded = True
            return [], []
        except OSError as exc:
            self._set_error("read", exc)
            return None
        self._loaded = True
        if raw.startswith(codecs.BOM_UTF8):
            raw = raw[len(codecs.BOM_UTF8) :]
        records: list[HistoryEntry | Boundary] = []
        foreign: list[str] = []
        seen: set[str] = set()
        for number, chunk in enumerate(raw.split(b"\n"), start=1):
            chunk = chunk.rstrip(b"\r")
            if not chunk.strip():
                continue
            try:
                parsed = parse_line(chunk.decode("utf-8"))
            except UnicodeDecodeError:
                reason = "not_utf8"
            except LineError as exc:
                reason = exc.reason
            else:
                if isinstance(parsed, Foreign):
                    foreign.append(parsed.text)
                    continue
                if isinstance(parsed, Boundary) or parsed.id not in seen:
                    if isinstance(parsed, HistoryEntry):
                        seen.add(parsed.id)
                    records.append(parsed)
                    continue
                reason = "duplicate_id"
            # Never the line's text (HIS-7): its number and a fixed reason only.
            log.warning("history: line %d of the history file skipped (%s)", number, reason)
        return records, foreign

    def _late_load(self) -> bool:
        """Read a file that could not be read at start and merge it in before anything is written."""
        parsed = self._read_file()
        if parsed is None:
            return False
        records, foreign = parsed
        self._foreign = foreign
        for entry_id in self._merge(records):
            self._publish("added", entry_id)
        self._drop_leading_boundaries()
        self._publish_removed(self._trim())
        return True

    def _store_closed(self, item: _Item) -> None:
        """After an exchange closed or a boundary was set: apply the limit, then append or rewrite."""
        removed = self._trim()
        self._publish_removed(removed)
        trimmed_file = any(r.persist for r in removed)
        if self._save:
            if trimmed_file or not self._synced or not self._loaded:
                self._sync()
            elif item.persist and all(r is not item for r in removed):
                self._append(item)
        elif trimmed_file:
            self._file_stale = True  # left for the user to clear; never written while saving is off

    def _line(self, item: _Item) -> str:
        if item.entry is None:
            return dump_line(boundary_record(Boundary(item.t)))
        return dump_line(entry_record(item.entry))

    def _append(self, item: _Item) -> None:
        data = (self._line(item) + "\n").encode("utf-8")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a+b") as fh:
                end = fh.seek(0, os.SEEK_END)
                if end > 0:
                    fh.seek(end - 1)
                    if fh.read(1) != b"\n":
                        data = b"\n" + data  # a line cut by a crash stays alone and is skipped
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            self._synced = False
            self._set_error("write", exc)
            return
        self._error = None

    def _sync(self) -> bool:
        """Rewrite the file with the persisted items (atomic replace); delete it if that leaves nothing
        while saving is off. A file not read yet is read and merged first."""
        if not self._loaded and not self._late_load():
            self._synced = False
            return False
        lines = list(self._foreign)
        lines.extend(self._line(item) for item in self._items if item.persist and not item.is_open)
        try:
            if not lines and not self._save:
                self._path.unlink(missing_ok=True)
            else:
                atomic_write_text(self._path, "".join(line + "\n" for line in lines))
        except OSError as exc:
            self._synced = False
            self._set_error("write", exc)
            return False
        self._synced = True
        self._file_stale = False
        self._error = None
        return True

    def _set_error(self, operation: str, exc: OSError) -> None:
        code = f"{operation}: {type(exc).__name__}"
        if code != self._error:
            log.warning("history: file %s failed (%s); history continues in memory", operation, type(exc).__name__)
        self._error = code

    # --- events -----------------------------------------------------------------------------------

    def _publish(self, change: HistoryChange, entry_id: str | None = None) -> None:
        if self._bus is not None:
            self._bus.publish(HistoryChanged(change=change, entry_id=entry_id))

    def _publish_removed(self, removed: Iterable[_Item]) -> None:
        for item in removed:
            if item.entry is not None:
                self._publish("deleted", item.entry.id)


# --- text helpers ---------------------------------------------------------------------------------


def _searchable(entry: HistoryEntry) -> str:
    parts = [entry.title, entry.phrase or "", entry.data.text if entry.data else "", answer_text(entry.answer)]
    return "\n".join(parts).casefold()


def _export_block(entry: HistoryEntry) -> str:
    request = entry.title
    if entry.data is not None and entry.data.text.strip():
        request = f"{request}: {entry.data.text}"
    lines = [f"[{entry.t}] {request}"]
    marks: list[str] = []
    if entry.answer is not None and entry.answer.standard is not None:
        marks.append(entry.answer.standard)
    if entry.answer_deleted:
        marks.append("answer_deleted")
    if entry.status is None:
        marks.append("running" if entry.background else "open")
    elif entry.status == "interrupted":
        marks.append(f"interrupted: {entry.stopped_at}" if entry.stopped_at else "interrupted")
    elif entry.status == "error":
        marks.append(f"error: {entry.error.code}" if entry.error else "error")
    body = " ".join(part for part in (answer_text(entry.answer), " ".join(f"[{m}]" for m in marks)) if part)
    if body:
        lines.append(f"[{entry.t_answer}] {body}" if entry.t_answer else body)
    return "\n".join(lines) + "\n"
