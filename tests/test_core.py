# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""core: settings, templates, locales, responses, registry, consents, log privacy."""

import dataclasses
import json
import random
import typing
from pathlib import Path

import pytest

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ConsentRequiredError, ContractVersionError, ProviderError
from tamakamo.contracts.events import EVENT_TYPES, RequestReceived, ResultSay, SettingsChanged
from tamakamo.contracts.common import RequestData
from tamakamo.core.clock import SessionClock
from tamakamo.core.consents import FileConsentStore
from tamakamo.core.files import load_yaml
from tamakamo.core.locale import Locales
from tamakamo.core.log import TEXT_FIELDS, AppLog
from tamakamo.core.paths import AppPaths, expand_path, is_latin_path
from tamakamo.core.registry import ProviderRegistry, validate_provider_settings
from tamakamo.core.responses import ResponseFiles
from tamakamo.core.settings import SettingsStore, default_settings, migrate
from tamakamo.core.template import Template, TemplateError

# --- paths ----------------------------------------------------------------------------------------


def test_paths_follow_the_architecture(tmp_path: Path) -> None:
    paths = AppPaths.from_environment(tmp_path, env={"APPDATA": r"C:\Users\u\AppData\Roaming", "LOCALAPPDATA": r"C:\Users\u\AppData\Local"})
    assert paths.settings_file == Path(r"C:\Users\u\AppData\Roaming\Tamakamo\settings.yaml")
    assert paths.history_file == Path(r"C:\Users\u\AppData\Roaming\Tamakamo\history\history.jsonl")
    assert paths.logs_dir == Path(r"C:\Users\u\AppData\Local\Tamakamo\logs")
    assert expand_path(r"%LOCALAPPDATA%\Tamakamo\models", {"LOCALAPPDATA": r"D:\L"}) == Path(r"D:\L\Tamakamo\models")
    assert expand_path(r"%NOPE%\x", {}) == Path(r"%NOPE%\x")
    assert is_latin_path(r"D:\models") and not is_latin_path(r"D:\модели")


# --- settings -------------------------------------------------------------------------------------


def test_missing_file_is_created_with_defaults(tmp_path: Path, recording_bus) -> None:  # type: ignore[no-untyped-def]
    store = SettingsStore(tmp_path / "settings.yaml", recording_bus)
    assert store.load() == []
    assert store.get("history.max_entries") == 1000 and store.get("audio.other_apps.mode") == "duck"
    assert load_yaml((tmp_path / "settings.yaml").read_text(encoding="utf-8")).data["version"] == 1
    assert recording_bus.of("settings.changed") == [SettingsChanged(keys=(), version=1)]


def test_invalid_file_keeps_the_last_valid_settings_and_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text("version: 1\nhistory:\n  max_entries: 50\n", encoding="utf-8")
    store = SettingsStore(path)
    assert store.load() == [] and store.get("history.max_entries") == 50
    path.write_text("version: 1\nhistory:\n  max_entries: 70\n  colour: blue\n", encoding="utf-8")
    errors = store.reload()
    assert len(errors) == 1 and errors[0].line == 4 and "history.colour" in str(errors[0])
    assert store.get("history.max_entries") == 50  # last valid version applies
    path.write_text("version: 1\nhistory: [unclosed\n", encoding="utf-8")
    errors = store.reload()
    assert errors[0].line is not None and store.get("history.max_entries") == 50


def test_start_with_an_invalid_file_uses_the_last_valid_copy(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text("ui: {language: ru}\n", encoding="utf-8")
    SettingsStore(path).load()
    path.write_text("ui: {language: 7}\n", encoding="utf-8")
    store = SettingsStore(path)
    errors = store.load()
    assert errors and errors[0].line == 1
    assert store.get("ui.language") == "ru"


def test_update_validates_writes_and_publishes_changed_keys(tmp_path: Path, recording_bus) -> None:  # type: ignore[no-untyped-def]
    store = SettingsStore(tmp_path / "settings.yaml", recording_bus)
    store.load()
    assert store.update({"ui.language": "ru", "cues.volume": 0.3}) == []
    assert recording_bus.of("settings.changed")[-1] == SettingsChanged(keys=("cues.volume", "ui.language"), version=2)
    assert SettingsStore(tmp_path / "settings.yaml").get("ui.language") == "en"  # not loaded yet
    fresh = SettingsStore(tmp_path / "settings.yaml")
    fresh.load()
    assert fresh.get("ui.language") == "ru" and fresh.get("cues.volume") == 0.3
    errors = store.update({"cues.volume": 3})
    assert errors and store.get("cues.volume") == 0.3 and store.version == 2


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"components.models_dir": r"D:\модели"}, "Latin"),
        ({"audio.input_device": {"name": 5}}, "audio.input_device"),
        ({"languages.data": []}, "at least 1"),
        ({"languages.output": ["en", "en"]}, "repeat"),
        ({"responses.mode": "loud"}, "words, cue, both"),
        ({"languages.script_voices": {"Latin": "it"}}, "invalid value"),
    ],
)
def test_settings_rules(tmp_path: Path, changes: dict, fragment: str) -> None:
    store = SettingsStore(tmp_path / "settings.yaml")
    store.load()
    errors = store.update(changes)
    assert errors and fragment in str(errors[0]), errors


def test_device_and_voice_alternatives() -> None:
    from tamakamo.core.settings import validate

    out, errors = validate({"audio": {"output_device": {"name": "Speakers (Realtek(R) Audio)"}},
                            "output": {"voices": {"en": "piper-en", "it": {"id": "piper-it", "speaker": 2}}}})  # fmt: skip
    assert errors == []
    assert out["audio"]["output_device"] == {"name": "Speakers (Realtek(R) Audio)", "hostapi": "Windows WASAPI"}


def test_provider_subtrees_are_checked_against_descriptors(tmp_path: Path) -> None:
    descriptor = ProviderDescriptor("lmstudio", "llm", 1, "LM Studio", settings=(
        SettingSpec("address", "string", default="http://127.0.0.1:1234"),
        SettingSpec("context_length", "number", default=8192),
        SettingSpec("reasoning", "flag", default=False),
    ))  # fmt: skip
    store = SettingsStore(tmp_path / "settings.yaml", validators={
        "llm.settings": lambda value, path: validate_provider_settings(descriptor, value, path)[1]
    })  # fmt: skip
    store.load()
    assert store.update({"llm.settings": {"context_length": 4096}}) == []
    errors = store.update({"llm.settings": {"context_lenght": 4096}})
    assert errors and "llm.settings.context_lenght" in str(errors[0])


def test_newer_format_is_refused() -> None:
    with pytest.raises(ValueError, match="newer version"):
        migrate({"version": 2})
    assert migrate(default_settings()) == (default_settings(), False)


# --- templates ------------------------------------------------------------------------------------


def test_template_substitutes_once_and_keeps_user_braces() -> None:
    t = Template("Reply in {answer_language}: \"{data}\" {{literal}}", allowed={"answer_language", "data"})
    assert t.render({"answer_language": "Russian", "data": "{data} {answer_language}"}) == (
        'Reply in Russian: "{data} {answer_language}" {literal}'
    )


@pytest.mark.parametrize("text", ["{unknown}", "{", "}", "{ data }", "{1x}"])
def test_template_errors_at_load(text: str) -> None:
    with pytest.raises(TemplateError):
        Template(text, allowed={"data"})


# --- locales --------------------------------------------------------------------------------------


def write_locale(folder: Path, language: str, strings: dict[str, str], name: str = "X") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data = {"meta": {"language": language, "name": name, "version": 1}, "strings": strings}
    (folder / f"{language}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_missing_strings_come_from_english(tmp_path: Path) -> None:
    write_locale(tmp_path / "shipped", "en", {"tray.stop": "Stop", "tray.exit": "Exit", "x.hello": "Hello, {name}"}, "English")
    write_locale(tmp_path / "shipped", "ru", {"tray.stop": "Стоп"}, "Русский")
    locales = Locales(tmp_path / "shipped")
    assert locales.load() == []
    assert locales.text("tray.stop", "ru") == "Стоп"
    assert locales.text("tray.exit", "ru") == "Exit"
    assert locales.text("x.hello", "ru", name="{name}") == "Hello, {name}"
    assert locales.text("x.nothing", "ru") == "x.nothing"
    assert locales.missing("ru") == ["tray.exit", "x.hello"]


def test_a_user_language_file_appears_without_code_changes(tmp_path: Path) -> None:
    write_locale(tmp_path / "shipped", "en", {"tray.stop": "Stop"}, "English")
    write_locale(tmp_path / "user", "uk", {"tray.stop": "Стоп"}, "Українська")
    write_locale(tmp_path / "user", "en", {"tray.stop": "Halt"}, "English")
    locales = Locales(tmp_path / "shipped", tmp_path / "user")
    locales.load()
    assert [(i.language, i.user) for i in locales.languages()] == [("en", False), ("uk", True)]
    assert locales.text("tray.stop", "uk") == "Стоп" and locales.text("tray.stop", "en") == "Halt"


def test_broken_locale_file_is_reported(tmp_path: Path) -> None:
    write_locale(tmp_path, "en", {"a": "b"})
    (tmp_path / "ru.json").write_text('{"meta": {"language": "ru", "name": "R"}, "strings": {"a": "{oops"}}', encoding="utf-8")
    errors = Locales(tmp_path).load()
    assert len(errors) == 1 and "ru.json" in str(errors[0])


# --- responses ------------------------------------------------------------------------------------


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def responses(tmp_path: Path) -> ResponseFiles:
    write(tmp_path / "shipped" / "en.yaml", "version: 1\nlanguage: en\nresponses:\n  not_recognized: {text: Command not recognized}\n  stopped: {text: Stopped, mode: cue}\n")
    write(tmp_path / "shipped" / "ru.yaml", "version: 1\nlanguage: ru\nresponses:\n  stopped: {text: Остановлено, mode: cue}\n")
    files = ResponseFiles(tmp_path / "shipped", tmp_path / "responses.yaml", default_mode=lambda: "both", rng=random.Random(1))
    assert files.load() == []
    return files


def test_responses_merge_field_by_field_without_language_fallback(tmp_path: Path, responses: ResponseFiles) -> None:
    assert responses.text("not_recognized", "en") == "Command not recognized"
    assert responses.text("not_recognized", "ru") is None  # never another language (RSP-2, RSP-4)
    assert responses.mode("stopped", "ru") == "cue" and responses.mode("not_recognized", "en") == "both"
    write(tmp_path / "responses.yaml", "version: 1\nresponses:\n  en:\n    stopped: {mode: words}\n    not_recognized: {text: [\"Sorry?\", \"Again please\"]}\n  it:\n    stopped: {text: Fermato}\n")
    assert responses.load() == []
    assert responses.text("stopped", "en") == "Stopped" and responses.mode("stopped", "en") == "words"
    assert {responses.text("not_recognized", "en") for _ in range(20)} == {"Sorry?", "Again please"}
    assert responses.languages() == ["en", "it", "ru"] and responses.text("stopped", "it") == "Fermato"


def test_invalid_user_responses_keep_the_last_valid_version(tmp_path: Path, responses: ResponseFiles) -> None:
    write(tmp_path / "responses.yaml", "version: 1\nresponses:\n  en:\n    stopped: {text: Halted}\n")
    responses.load()
    write(tmp_path / "responses.yaml", "version: 1\nresponses:\n  en:\n    stoped: {text: Typo}\n")
    errors = responses.load()
    assert errors and errors[0].line == 4 and "unknown response code" in str(errors[0])
    assert responses.text("stopped", "en") == "Halted"


# --- registry and consents ------------------------------------------------------------------------

LOCAL = ProviderDescriptor("fake", "synthesizer", 1, "Fake", settings=(SettingSpec("rate", "number", default=1.0),))
ONLINE = ProviderDescriptor("cloud", "llm", 1, "Cloud LLM", locality="online", settings=(SettingSpec("address", "string"),))


def test_registry_creates_by_descriptor_with_defaults(tmp_path: Path) -> None:
    registry = ProviderRegistry(FileConsentStore(tmp_path / "c.json"), offline_only=lambda: True)
    registry.register(LOCAL, lambda settings: ("made", dict(settings)))
    assert registry.descriptors("synthesizer") == [LOCAL]
    assert registry.create("synthesizer", "fake", {}) == ("made", {"rate": 1.0})
    with pytest.raises(ProviderError) as info:
        registry.create("synthesizer", "fake", {"rate": "fast"})
    assert info.value.code == "invalid_settings"
    with pytest.raises(ProviderError) as info:
        registry.create("synthesizer", "missing", {})
    assert info.value.code == "no_provider"
    with pytest.raises(ValueError):
        registry.register(LOCAL, lambda s: None)


def test_contract_version_is_checked_on_connection(tmp_path: Path) -> None:
    registry = ProviderRegistry(FileConsentStore(tmp_path / "c.json"), offline_only=lambda: False)
    registry.register(dataclasses.replace(LOCAL, id="old", api=0), lambda s: "never")
    with pytest.raises(ContractVersionError) as info:
        registry.create("synthesizer", "old", {})
    assert info.value.declared == 0 and info.value.current == 1


def test_online_provider_is_never_created_without_consent(tmp_path: Path) -> None:
    """ARC-10: offline only blocks everything; otherwise consent per provider."""
    consents = FileConsentStore(tmp_path / "consents.json")
    offline = {"value": True}
    calls: list[str] = []
    registry = ProviderRegistry(consents, offline_only=lambda: offline["value"])
    registry.register(ONLINE, lambda s: calls.append("created"))
    consents.grant("cloud")
    with pytest.raises(ConsentRequiredError) as info:
        registry.create("llm", "cloud", {})
    assert info.value.offline_only
    offline["value"] = False
    consents.revoke("cloud")
    with pytest.raises(ConsentRequiredError):
        registry.create("llm", "cloud", {})
    assert calls == []
    consents.grant("cloud")
    assert FileConsentStore(tmp_path / "consents.json").has("cloud")
    registry.create("llm", "cloud", {})
    assert calls == ["created"]


# --- log ------------------------------------------------------------------------------------------


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_log_holds_no_request_text_by_default(tmp_path: Path, recording_bus) -> None:  # type: ignore[no-untyped-def]
    log_text = {"on": False}
    app_log = AppLog(tmp_path, SessionClock(), log_text=lambda: log_text["on"])
    app_log.attach(recording_bus.bus)
    recording_bus.publish(RequestReceived("r1", "voice", "question", RequestData("tell me about the colosseum", "en", "vad")))
    recording_bus.publish(ResultSay("r1", text="The Colosseum is huge.", language="en", sentence_id=0))
    recording_bus.bus.flush()
    log_text["on"] = True
    recording_bus.publish(ResultSay("r1", text="Debug text.", language="en", sentence_id=1))
    recording_bus.bus.flush()
    records = read_log(tmp_path / "tamakamo.jsonl")
    raw = (tmp_path / "tamakamo.jsonl").read_text(encoding="utf-8")
    assert "colosseum" not in raw.lower()
    assert records[0]["kind"] == "request.received" and records[0]["data"] == {
        "text": None, "text_len": 27, "language": "en", "evidence": "vad", "error": None
    }  # fmt: skip
    assert records[1]["text"] is None and records[1]["text_len"] == 22
    assert records[2]["text"] == "Debug text."  # SEC-3 debug switch


def test_log_rotates_by_size(tmp_path: Path) -> None:
    app_log = AppLog(tmp_path, SessionClock(), max_bytes=400, backups=2)
    for i in range(30):
        app_log.write("timing", stage="llm", n=i)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tamakamo.1.jsonl", "tamakamo.2.jsonl", "tamakamo.jsonl"]
    assert read_log(tmp_path / "tamakamo.jsonl")[-1]["n"] == 29


# Text fields that hold no request or answer text: ids, codes, titles, names of devices and states.
NOT_USER_TEXT = {
    "request_id", "command_id", "source", "aborted", "language", "evidence", "error", "state", "mic",
    "by", "rewind", "stage", "task_id", "title", "started_at", "code", "standard", "change", "entry_id",
    "component_id", "reason", "cause", "action", "keys", "direction",
}  # fmt: skip


def test_every_event_text_field_is_classified_for_the_log() -> None:
    """A new event field of type text must be either listed in TEXT_FIELDS or known to hold no user text."""
    for topic, cls in EVENT_TYPES.items():
        hints = typing.get_type_hints(cls)
        for f in dataclasses.fields(cls):
            if "str" not in repr(hints[f.name]):
                continue
            if f.name in TEXT_FIELDS.get(topic, ()) or f.name in NOT_USER_TEXT:
                continue
            if "RequestData" in repr(hints[f.name]):
                assert "data.text" in TEXT_FIELDS.get(topic, ()), topic
                continue
            pytest.fail(f"{topic}.{f.name}: classify it in TEXT_FIELDS or NOT_USER_TEXT")
