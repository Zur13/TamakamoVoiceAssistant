# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Line format of ``history.jsonl``, version 1 (architecture 4.5, D19).

One closed exchange per line, or a dialogue boundary ``{"v":1,"kind":"new_dialog","t":…}``. Fields that
are absent take their defaults (``background`` false, ``repeatable`` true …); ``phrase``, ``data`` and
``answer`` are always written, null when empty. Lines of another version, or of a kind this version does
not know, are kept verbatim and never interpreted. ``LineError`` reasons are fixed codes: a line's text
never reaches an exception message or the log (HIS-7, SEC-3).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast, get_args

from tamakamo.contracts.common import (
    Answer,
    EntryStatus,
    ErrorInfo,
    RequestData,
    RequestSource,
    RequestStage,
    ResponseCode,
    Segment,
)
from tamakamo.contracts.history import HistoryEntry

FORMAT_VERSION = 1
BOUNDARY_KIND = "new_dialog"

SOURCES = frozenset(get_args(RequestSource))
STATUSES = frozenset(get_args(EntryStatus))
STAGES = frozenset(get_args(RequestStage))


class LineError(ValueError):
    """A line that cannot be read. ``reason`` is a fixed code, never the line's text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Boundary:
    """A "New dialogue" boundary (HIS-8)."""

    t: str


@dataclass(frozen=True, slots=True)
class Foreign:
    """A line of another format version or an unknown kind, kept verbatim."""

    text: str


ParsedLine = HistoryEntry | Boundary | Foreign


# --- time -----------------------------------------------------------------------------------------


def utc_now() -> str:
    """The wall clock as history stores it: UTC ISO 8601 to the second, ``2026-12-07T09:42:30Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def time_key(t: object) -> float | None:
    """Seconds since the epoch of an ISO 8601 time (naive times count as UTC); None if not a time."""
    if not isinstance(t, str):
        return None
    try:
        moment = datetime.fromisoformat(t)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp()


# --- text -----------------------------------------------------------------------------------------


def answer_text(answer: Answer | None) -> str:
    """The text of an answer's segments as one string; a space joins parts that meet without one."""
    if answer is None:
        return ""
    out = ""
    for segment in answer.segments:
        if not segment.text:
            continue
        if out and not out[-1].isspace() and not segment.text[0].isspace():
            out += " "
        out += segment.text
    return out


def has_text(answer: Answer | None) -> bool:
    """True if the answer has text (a standard response alone has none)."""
    return answer is not None and any(segment.text.strip() for segment in answer.segments)


# --- writing --------------------------------------------------------------------------------------


def entry_record(entry: HistoryEntry) -> dict[str, Any]:
    """The JSON object of a closed exchange, keys in the order of architecture 4.5."""
    if entry.status is None:
        raise ValueError("an open entry is never written")
    record: dict[str, Any] = {
        "v": FORMAT_VERSION,
        "id": entry.id,
        "request_id": entry.request_id,
        "t": entry.t,
        "t_answer": entry.t_answer,
        "source": entry.source,
        "command_id": entry.command_id,
        "title": entry.title,
        "phrase": entry.phrase,
        "data": None if entry.data is None else {"text": entry.data.text, "language": entry.data.language},
        "answer": _answer_record(entry.answer),
        "status": entry.status,
    }
    if entry.stopped_at is not None:
        record["stopped_at"] = entry.stopped_at
    if entry.error is not None:
        record["error"] = {"code": entry.error.code}
    record["complete"] = entry.complete
    record["context"] = entry.context
    if entry.repeats is not None:
        record["repeats"] = entry.repeats
    if entry.background:
        record["background"] = True
    if not entry.repeatable:
        record["repeatable"] = False
    if entry.answer_deleted:
        record["answer_deleted"] = True
    return record


def boundary_record(boundary: Boundary) -> dict[str, Any]:
    return {"v": FORMAT_VERSION, "kind": BOUNDARY_KIND, "t": boundary.t}


def dump_line(record: Mapping[str, Any]) -> str:
    """One compact JSON line, UTF-8 text as is; escaped only if it holds unpaired surrogates."""
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:
        line = json.dumps(record, ensure_ascii=True, separators=(",", ":"))
    return line


def _answer_record(answer: Answer | None) -> dict[str, Any] | None:
    if answer is None:
        return None
    record: dict[str, Any] = {}
    if answer.segments or answer.standard is None:
        record["segments"] = [{"language": s.language, "text": s.text} for s in answer.segments]
    if answer.standard is not None:
        record["standard"] = answer.standard
    return record


# --- reading --------------------------------------------------------------------------------------


def parse_line(text: str) -> ParsedLine:
    """Read one line (without its line break). Raises ``LineError`` for a line that cannot be read."""
    try:
        data = json.loads(text)
    except ValueError:
        raise LineError("not_json") from None
    if not isinstance(data, dict):
        raise LineError("not_object")
    version = data.get("v")
    if isinstance(version, bool) or not isinstance(version, int):
        raise LineError("no_version")
    if version != FORMAT_VERSION:
        return Foreign(text)
    kind = data.get("kind")
    if kind is not None:
        if kind != BOUNDARY_KIND:
            return Foreign(text)
        if time_key(data.get("t")) is None:
            raise LineError("bad_boundary")
        return Boundary(data["t"])
    return _entry(data)


def _entry(d: Mapping[str, Any]) -> HistoryEntry:
    if time_key(d.get("t")) is None:
        raise LineError("bad_time")
    return HistoryEntry(
        id=_text(d, "id", required=True),
        request_id=_text(d, "request_id"),
        t=d["t"],
        source=cast(RequestSource, _choice(d, "source", SOURCES)),
        command_id=_text(d, "command_id"),
        title=_text(d, "title"),
        phrase=_optional_text(d, "phrase"),
        data=_data(d.get("data")),
        answer=_answer(d.get("answer")),
        status=cast(EntryStatus, _choice(d, "status", STATUSES)),
        t_answer=_optional_text(d, "t_answer"),
        stopped_at=cast(RequestStage | None, _optional_choice(d, "stopped_at", STAGES)),
        error=_error(d.get("error")),
        complete=_flag(d, "complete", False),
        context=_flag(d, "context", False),
        repeats=_optional_text(d, "repeats"),
        background=_flag(d, "background", False),
        repeatable=_flag(d, "repeatable", True),
        answer_deleted=_flag(d, "answer_deleted", False),
    )


def _text(d: Mapping[str, Any], key: str, required: bool = False) -> str:
    value = d.get(key)
    if not isinstance(value, str) or (required and not value):
        raise LineError(f"bad_{key}")
    return value


def _optional_text(d: Mapping[str, Any], key: str) -> str | None:
    value = d.get(key)
    if value is not None and not isinstance(value, str):
        raise LineError(f"bad_{key}")
    return value


def _choice(d: Mapping[str, Any], key: str, allowed: frozenset[str]) -> str:
    value = d.get(key)
    if value not in allowed:
        raise LineError(f"bad_{key}")
    return cast(str, value)


def _optional_choice(d: Mapping[str, Any], key: str, allowed: frozenset[str]) -> str | None:
    value = d.get(key)
    if value is not None and value not in allowed:
        raise LineError(f"bad_{key}")
    return value


def _flag(d: Mapping[str, Any], key: str, default: bool) -> bool:
    value = d.get(key, default)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise LineError(f"bad_{key}")
    return value


def _data(value: Any) -> RequestData | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LineError("bad_data")
    return RequestData(text=_text(value, "text"), language=_optional_text(value, "language"))


def _answer(value: Any) -> Answer | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LineError("bad_answer")
    raw_segments = value.get("segments") or []
    if not isinstance(raw_segments, list):
        raise LineError("bad_answer")
    segments: list[Segment] = []
    for raw in raw_segments:
        if not isinstance(raw, dict):
            raise LineError("bad_answer")
        segments.append(Segment(language=_optional_text(raw, "language"), text=_text(raw, "text")))
    standard = value.get("standard")
    if standard is not None and (not isinstance(standard, str) or not standard):
        raise LineError("bad_answer")
    return Answer(segments=tuple(segments), standard=cast(ResponseCode | None, standard))


def _error(value: Any) -> ErrorInfo | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LineError("bad_error")
    return ErrorInfo(code=_text(value, "code"))
