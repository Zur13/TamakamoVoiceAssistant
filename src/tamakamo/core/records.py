# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""JSON records of contract objects (D2: events and contract objects are serialisable).

An event record is flat: ``{"seq": …, "t": …, "kind": <topic>, <event fields>…}`` (architecture 5.1).
Audio arrays are never serialised.
"""

import dataclasses
import types
import typing
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

from tamakamo.contracts.core import Envelope
from tamakamo.contracts.events import EVENT_TYPES, Event

RESERVED_KEYS = frozenset({"seq", "t", "kind"})


def to_record(value: Any) -> Any:
    """Convert a contract value to JSON-compatible data."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_record(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (tuple, list)):
        return [to_record(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): to_record(item) for key, item in value.items()}
    if isinstance(value, (frozenset, set)):
        return sorted(to_record(item) for item in value)
    if isinstance(value, PurePath):
        return str(value)
    raise TypeError(f"not serialisable in a contract record: {type(value).__name__}")


def event_record(envelope: Envelope) -> dict[str, Any]:
    """The flat record of a delivered event."""
    record: dict[str, Any] = {"seq": envelope.seq, "t": envelope.t, "kind": envelope.topic}
    fields = to_record(envelope.event)
    clash = RESERVED_KEYS.intersection(fields)
    if clash:
        raise ValueError(f"event field names clash with record keys: {sorted(clash)}")
    record.update(fields)
    return record


def event_from_record(record: Mapping[str, Any]) -> Event:
    """Rebuild an event from its record (the reverse of ``event_record``; ``seq`` and ``t`` dropped)."""
    cls = EVENT_TYPES[record["kind"]]
    fields = {k: v for k, v in record.items() if k not in RESERVED_KEYS}
    return typing.cast(Event, _build(cls, fields))


def _build(cls: type, data: Mapping[str, Any]) -> Any:
    hints = typing.get_type_hints(cls)
    kwargs = {f.name: _convert(hints[f.name], data[f.name]) for f in dataclasses.fields(cls) if f.name in data}
    return cls(**kwargs)


def _convert(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        for arg in typing.get_args(tp):
            if dataclasses.is_dataclass(arg) and isinstance(value, Mapping):
                return _build(arg, value)
        for arg in typing.get_args(tp):
            if typing.get_origin(arg) is tuple and isinstance(value, list):
                return _convert(arg, value)
        return value
    if dataclasses.is_dataclass(tp) and isinstance(value, Mapping):
        return _build(tp, value)
    if origin is tuple and isinstance(value, list):
        args = typing.get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], item) for item in value)
        return tuple(_convert(arg, item) for arg, item in zip(args, value, strict=True))
    return value
