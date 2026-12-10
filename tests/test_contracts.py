# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts package v1: events, value objects, versions and serialisation (ARC-11, D2)."""

import collections.abc
import dataclasses
import importlib
import inspect
import json
import pkgutil
import types
import typing
from pathlib import Path
from typing import Any

import pytest

import tamakamo.contracts as contracts
from tamakamo.contracts.common import RequestData
from tamakamo.contracts.core import Envelope
from tamakamo.contracts.events import EVENT_TYPES, Event
from tamakamo.contracts.version import API_VERSIONS, CONTRACTS_VERSION, PROVIDER_KINDS
from tamakamo.core.records import event_from_record, event_record, to_record

# Topics of architecture 5.1. Removing or renaming one is an incompatible change of `events`.
ARCHITECTURE_TOPICS = {
    "request.received", "input.state", "request.cancel", "request.replaced", "output.resume",
    "request.stage", "request.finished", "task.state", "result.say", "result.show", "result.done",
    "result.error", "speech.state", "speech.start", "speech.end", "speech.done", "commands.changed",
    "history.changed", "action.start", "action.say", "action.show", "action.done", "action.error",
    "llm.first_token", "component.progress", "component.state", "app.state", "platform.command",
    "power.state", "settings.changed", "audio.devices_changed",
}  # fmt: skip


def contract_modules() -> list[types.ModuleType]:
    return [
        importlib.import_module(f"{contracts.__name__}.{info.name}")
        for info in pkgutil.iter_modules(contracts.__path__)
    ]


def contract_dataclasses() -> list[type]:
    found = {}
    for module in contract_modules():
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if dataclasses.is_dataclass(obj) and obj.__module__ == module.__name__:
                found[obj.__qualname__] = obj
    return list(found.values())


def sample(tp: Any, depth: int = 0) -> Any:
    """A non-default sample value of a contract field type; recursive types stop at depth 2."""
    origin = typing.get_origin(tp)
    if origin is typing.Literal:
        return typing.get_args(tp)[-1]
    if origin in (typing.Union, types.UnionType):
        return sample(next(arg for arg in typing.get_args(tp) if arg is not type(None)), depth)
    if origin is tuple:
        return () if depth > 2 else (sample(typing.get_args(tp)[0], depth + 1),) * 2
    if origin in (frozenset, collections.abc.Set):
        return frozenset({"en", "ru"})
    if origin is collections.abc.Mapping or tp is collections.abc.Mapping:
        return {"latin": "it", "nested": {"history": 2}}
    if tp is typing.Any:
        return "any"
    if tp is Path:
        return Path("C:/models/vosk")
    if tp is str:
        return "текст «ё» text"
    if tp is bool:
        return True
    if tp is int:
        return 7
    if tp is float:
        return 1.25
    if dataclasses.is_dataclass(tp):
        hints = typing.get_type_hints(tp)
        return tp(**{f.name: sample(hints[f.name], depth + 1) for f in dataclasses.fields(tp)})
    raise AssertionError(f"no sample for {tp!r}")


def test_event_topics_match_the_architecture() -> None:
    assert set(EVENT_TYPES) == ARCHITECTURE_TOPICS


@pytest.mark.parametrize("topic", sorted(EVENT_TYPES))
def test_event_class_is_a_frozen_event_with_its_topic(topic: str) -> None:
    cls = EVENT_TYPES[topic]
    assert issubclass(cls, Event)
    assert cls.topic == topic
    assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
    assert not {"seq", "t", "kind"} & {f.name for f in dataclasses.fields(cls)}


@pytest.mark.parametrize("topic", sorted(EVENT_TYPES))
def test_event_round_trips_through_its_json_record(topic: str) -> None:
    event = sample(EVENT_TYPES[topic])
    record = event_record(Envelope(seq=3, t=1.5, event=event))
    assert record["kind"] == topic and record["seq"] == 3 and record["t"] == 1.5
    restored = event_from_record(json.loads(json.dumps(record, ensure_ascii=False)))
    assert restored == event


def test_nested_value_objects_survive_the_round_trip() -> None:
    event = EVENT_TYPES["request.received"](
        request_id="r-1",
        source="voice",
        command_id="question",
        data=RequestData(text="tell me about the colosseum", language="en", evidence="vad"),
    )
    restored = event_from_record(json.loads(json.dumps(event_record(Envelope(1, 0.0, event)))))
    assert isinstance(restored.data, RequestData)  # type: ignore[attr-defined]
    assert restored == event


def test_every_contract_value_object_is_frozen_and_serialisable() -> None:
    classes = contract_dataclasses()
    assert len(classes) > 40
    for cls in classes:
        assert cls.__dataclass_params__.frozen, cls.__qualname__  # type: ignore[attr-defined]
        hints = typing.get_type_hints(cls)
        if any("ndarray" in repr(hint) for hint in hints.values()):
            continue  # audio carriers never enter records (contracts document, section 3)
        if cls.__qualname__ == "Envelope":
            continue  # a delivery wrapper; its record is event_record()
        json.dumps(to_record(sample(cls)))


def test_records_refuse_audio() -> None:
    import numpy as np

    from tamakamo.contracts.input import AudioBlock

    with pytest.raises(TypeError):
        to_record(AudioBlock(samples=np.zeros(160, dtype=np.float32)))


def test_versions_cover_every_kind_and_contract() -> None:
    assert set(PROVIDER_KINDS) | {"events", "actions"} == set(API_VERSIONS)
    assert all(isinstance(v, int) and v >= 1 for v in API_VERSIONS.values())
    assert CONTRACTS_VERSION == max(API_VERSIONS.values())


def test_contracts_hold_no_logic() -> None:
    """Contracts define data and protocols; module-level functions would be logic (architecture 3.2)."""
    for module in contract_modules():
        functions = [
            name
            for name, obj in inspect.getmembers(module, inspect.isfunction)
            if obj.__module__ == module.__name__
        ]
        assert not functions, f"{module.__name__} defines functions: {functions}"


def test_protocols_are_protocols() -> None:
    from tamakamo.contracts import commands, components, core, history, input, llm, output, platform

    names = {
        core: ["EventBus", "Settings", "ProviderRegistry", "ConsentStore", "ResponseCatalog", "Subscription"],
        input: ["AudioPipeline", "PipelineContext", "PhraseBook", "PhraseChecker", "AudioSource",
                "PipelineAudio", "EchoCanceller", "WakeDetector", "CommandRecognizer", "Vad",
                "DataRecognizer", "InputSource", "InputAdmin"],
        commands: ["ActionType", "ActionTypeSource", "ActionContext", "CommandsAdmin"],
        history: ["HistoryStore", "HistoryAdmin"],
        llm: ["LlmProvider", "LlmService"],
        output: ["Synthesizer", "OutputSink", "OutputAdmin", "PlaybackReference", "PlaybackListener"],
        components: ["ComponentStore", "Downloader"],
        platform: ["AudioHost", "AudioStreamHolder", "OtherAudio", "ProcessRunner", "ProcessHandle",
                   "CredentialStore", "SystemProbe", "Tray", "Hotkeys", "Autostart"],
    }  # fmt: skip
    for module, protocol_names in names.items():
        for name in protocol_names:
            assert getattr(getattr(module, name), "_is_protocol", False), f"{module.__name__}.{name}"
