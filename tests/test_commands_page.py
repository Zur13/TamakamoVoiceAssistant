# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Commands page (CMD-1 ... CMD-4, CMD-6, CMD-7, CMD-17, CMD-24): phrase rules, the editor over
``commands.yaml``, the voice test in the pipeline and the page API."""

import http.client
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tamakamo.commands.editor import CommandsEditorService
from tamakamo.commands.phrase_rules import check_phrases, similarity
from tamakamo.commands.records import CommandsFile, builtin_commands
from tamakamo.contracts.events import CommandsChanged
from tamakamo.contracts.input import CommandResult, CommandTest, PhraseIssue
from tamakamo.contracts.llm import LlmSuggestion
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.files import load_yaml_file
from tamakamo.input.service import VoiceInput
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_pipeline import ECHO, STOP, Phrases, ScriptedRecognizer, at, audio
from test_ui import FakeSettings
from test_wake_samples import Rig as PipelineRig
from test_wake_samples import TimedDetector

ROOT = Path(__file__).resolve().parents[1]


def builtin(language: str) -> dict[str, Any]:
    return load_yaml_file(ROOT / "builtin" / f"{language}.yaml").data


# --- phrase rules (CMD-3) ----------------------------------------------------------------------------


def test_the_requirement_examples() -> None:
    others = {"light": ["turn on the light in the kitchen"], "stop": ["stop", "cancel"], "echo": ["echo"]}
    findings = {(f.phrase, f.code) for f in check_phrases("new", ["turn on the light", "stop all", "eco"], others, reserved=["stop"])}
    assert ("turn on the light", "prefix") in findings  # refused: the beginning of another phrase
    assert ("stop all", "reserved") in findings  # refused: a reserved word of "stop" elsewhere
    assert ("eco", "similar_word") in findings and ("eco", "single_word_risky") in findings  # warned only


def test_duplicates_repeats_and_unknown_words_are_refused() -> None:
    vocabulary = lambda phrases: [PhraseIssue("play mozart", ("mozart",))]  # noqa: E731
    findings = check_phrases("music", ["Play  Mozart!", "play mozart", "echo"], {"echo": ["echo"]}, vocabulary=vocabulary)
    codes = {f.code: f for f in findings}
    assert codes["repeated"].level == codes["duplicate"].level == codes["unknown_words"].level == "error"
    assert codes["unknown_words"].words == ("mozart",)


def test_similarity_and_shared_roots() -> None:
    assert similarity("translate", "translate") == 1.0 and similarity("abc", "") == 0.0
    assert round(similarity("kitten", "sitting"), 2) == 0.57
    near = check_phrases("a", ["weather forecast"], {"b": ["weather forecasts"]})
    assert near[0].code == "similar" and near[0].strong  # 94 % similar: strongly warned
    risky = check_phrases("a", ["music"], {"b": ["musical break"]})
    assert any(f.code == "single_word_risky" for f in risky)  # shares the root "music"
    assert check_phrases("stop", ["stop"], {}, reserved=["stop"])[0].code == "single_word"  # stop may use its own word


# --- the editor --------------------------------------------------------------------------------------


@pytest.fixture
def editor(tmp_path: Path, recording_bus) -> CommandsEditorService:  # type: ignore[no-untyped-def]
    file = CommandsFile(tmp_path / "commands.yaml")
    file.load(builtin_commands(builtin("en"), "en", {}))
    return CommandsEditorService(
        file, recording_bus.bus, language=lambda: "en", builtin_set=builtin,
        readiness=lambda c: "no_provider" if c.action_type.startswith("llm.") else None,
        title=lambda key, values: f"{key}:{values.get('from', '')}>{values.get('to', '')}",
        language_name=lambda code: code.upper(),
    )  # fmt: skip


def weather(**kw: Any) -> dict[str, Any]:
    record = {"title": "Weather", "phrases": {"en": ["weather forecast"]}, "data": {"mode": "none", "language": "none"},
              "action": {"type": "llm.answer", "params": {"prompt": "Give a short weather tip."}}}  # fmt: skip
    record.update(kw)
    return record


def test_listing_counts_and_readiness(editor: CommandsEditorService) -> None:
    listing = editor.listing()
    assert listing["language"] == "en" and listing["enabled"] == 5 and listing["trap_words"] is True
    assert listing["phrases"] == sum(len(c["record"]["phrases"]["en"]) for c in listing["commands"])
    ready = {c["record"]["id"]: c["ready"] for c in listing["commands"]}
    assert ready["question"] == "no_provider" and ready["echo"] is None  # CMD-7
    assert {c["record"]["id"]: c["single_word"] for c in listing["commands"]}["echo"] == ["echo"]


def test_a_draft_says_what_it_lacks_before_it_is_saved(editor: CommandsEditorService) -> None:
    """CMD-7 in the editor and the Translate wizard: the same readiness as the saved list."""
    assert editor.ready(weather()) == "no_provider"  # an LLM command without a model
    assert editor.ready(weather(phrases={})) == "no_phrases"
    assert editor.ready(weather(action={"type": "core.echo", "params": {}}, data={"mode": "required", "language": "@primary"})) is None
    assert editor.ready(weather(data={"mode": "required", "language": "none"})) is None  # errors are check's business


def test_a_new_command_saves_and_reloads_the_phrases(editor: CommandsEditorService, recording_bus) -> None:  # type: ignore[no-untyped-def]
    result = editor.save(weather(), None)
    assert result.ok and result.command_id == "weather"
    assert editor._file.current.get("weather").phrases["en"] == ("weather forecast",)
    recording_bus.bus.flush()
    assert recording_bus.of("commands.changed")  # the recogniser reloads without a model reload (CMD-1)
    clash = editor.save(weather(title="Weather 2", phrases={"en": ["weather forecast"]}), None)
    assert not clash.ok and clash.findings[0].code == "duplicate" and clash.command_id == "weather_2"
    bad = weather(title="Bad", phrases={"en": ["bad forecast"]}, data={"mode": "required", "language": "none"})
    assert editor.save(bad, None).errors  # the whole-file check refuses it


def test_builtins_keep_id_and_type_and_cannot_be_deleted(editor: CommandsEditorService) -> None:
    echo = next(c["record"] for c in editor.listing()["commands"] if c["record"]["id"] == "echo")
    changed = dict(echo, id="renamed", action={"type": "llm.answer"}, phrases={"en": ["echo", "say it back"]})
    assert editor.save(changed, "echo").ok
    record = editor._file.current.get("echo")
    assert record.action_type == "core.echo" and record.phrases["en"] == ("echo", "say it back")
    assert not editor.delete("echo")
    assert editor.save(weather(), None).ok and editor.delete("weather") and editor._file.current.get("weather") is None


def test_more_than_100_enabled_commands_need_confirmation(editor: CommandsEditorService) -> None:
    records = editor._file.raw_records()
    records += [{"id": f"c{i}", "phrases": {"en": []}, "action": {"type": "core.echo"}, "data": {"mode": "required"}} for i in range(95)]
    assert editor._file.save(records) == []
    result = editor.save(weather(), None)  # the 101st
    assert not result.ok and result.needs_confirmation == "too_many"
    assert editor.save(weather(), None, allow_many=True).ok
    assert editor.set_enabled("c0", False).ok
    assert editor.set_enabled("c0", True).needs_confirmation == "too_many"


def test_restoring_builtins_recreates_and_asks_before_replacing_own_phrases(editor: CommandsEditorService) -> None:
    records = [r for r in editor._file.raw_records() if r["id"] != "repeat"]  # removed by a hand edit
    next(r for r in records if r["id"] == "echo")["phrases"]["en"] = ["echo please"]
    assert editor._file.save(records) == []
    result = editor.restore_builtins(False)
    assert not result.ok and result.needs_confirmation == "replace_phrases" and result.detail == ("echo",)
    assert editor._file.current.get("repeat") is None  # nothing changed yet
    assert editor.restore_builtins(True).ok
    assert editor._file.current.get("repeat") is not None
    assert editor._file.current.get("echo").phrases["en"] == ("echo", "sound check")


def test_text_test_finds_the_command_and_the_nearest_other(editor: CommandsEditorService) -> None:
    match = editor.match("Explain more!")
    assert match.command_id == "explain" and match.exact and match.nearest_command is not None
    miss = editor.match("explain mor")
    assert miss.command_id is None and miss.nearest_command == "explain" and miss.nearest_similarity >= 0.9


def test_translate_drafts_from_templates_and_script_voices(editor: CommandsEditorService) -> None:
    drafts = editor.translate_drafts("it", "en", reverse=True, explain=True)
    forward, back = drafts
    assert forward["id"] == "translate_it_en" and forward["phrases"]["en"] == ["translate from italian"]
    assert forward["data"] == {"language": "it", "mode": "required"} and forward["output"] == {"language": "en"}
    assert forward["action"]["params"] == {"from": "it", "to": "en", "explain": True}
    assert back["phrases"]["en"] == ["translate into italian"] and back["title"] == "command.title.translate:EN>IT"
    russian = editor.translate_drafts("ru", "en", reverse=False, explain=False)[0]
    assert russian["output"]["script_voices"] == {"cyrillic": "ru"}  # LNG-13: different scripts
    assert editor.translate_drafts("de", "fr", reverse=False, explain=False)[0]["phrases"]["en"] == []  # manual input
    assert editor.save(forward, None).ok


def test_russian_templates_use_the_grammatical_forms(tmp_path: Path, recording_bus) -> None:  # type: ignore[no-untyped-def]
    file = CommandsFile(tmp_path / "commands.yaml")
    file.load(builtin_commands(builtin("ru"), "ru", {}))
    editor = CommandsEditorService(file, recording_bus.bus, language=lambda: "ru", builtin_set=builtin, readiness=lambda c: None)
    phrases = editor.translate_drafts("it", "ru", reverse=False, explain=False)[0]["phrases"]["ru"]
    assert phrases == ["перевод итальянского", "переведи итальянский"]


# --- the voice test in the pipeline (CMD-4) -------------------------------------------------------------


def test_the_voice_test_hears_a_phrase_and_runs_nothing(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    rig = PipelineRig(recording_bus.bus, audio(5.0, [(1.0, 1.6)]), TimedDetector([]), tmp_path)
    rig.engines.recognizer = ScriptedRecognizer("echo", at(1.7), at(1.6))
    rig.ctx.phrases = Phrases(ECHO, STOP)
    with rig:
        result = rig.voice.test_command(timeout_s=10)
        assert (result.command_id, result.phrase, result.reason) == ("echo", "echo", None) and result.confidence > 0.9
        assert rig.requests == [] and [e.state for e in recording_bus.of("input.state")] == ["idle"]
        rig.voice.set_paused(True)
        assert rig.voice.test_command(timeout_s=2).reason == "not_listening"


# --- the page API ------------------------------------------------------------------------------------------


class FakeVoice:
    def test_command(self, timeout_s: float = 15.0) -> CommandTest:
        return CommandTest("repeat", "repeat", "repeat", 0.97)


@dataclass
class Http:
    server: UiServer
    editor: CommandsEditorService

    def call(self, method: str, path: str, body: Any = None, confirm: str | None = None) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        headers = {"X-Tamakamo-Token": self.server.token, "Content-Type": "application/json"}
        if confirm:
            headers["X-Tamakamo-Confirm"] = confirm
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        return response.status, data


@pytest.fixture
def page(editor: CommandsEditorService, recording_bus) -> Iterator[Http]:  # type: ignore[no-untyped-def]
    texts = {"confirm.command_delete": "Delete {command}?", "confirm.restore_builtins": "Replace {commands}?"}
    settings = FakeSettings()
    backends = UiBackends(bus=recording_bus.bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
                          strings=lambda lang: texts, text=lambda key, lang: texts.get(key, key), app_state=lambda: "idle",
                          missing=lambda: [], input=FakeVoice(), commands_editor=editor)  # type: ignore[arg-type]  # fmt: skip
    api = UiApi(backends)
    server = UiServer(all_routes(api), PageHub(recording_bus.bus, api).serve, port=0)
    server.start()
    try:
        yield Http(server, editor)
    finally:
        server.stop()


def test_commands_page_api(page: Http) -> None:
    body = page.call("GET", "/api/commands")[1]
    assert body["enabled"] == 5 and body["types"] == ["llm.answer", "llm.translate", "llm.explain", "core.echo", "script.run"]
    check = page.call("POST", "/api/commands/check", {"record": weather(phrases={"en": ["stop now"]})})[1]
    assert check["errors"] == [] and {f["code"] for f in check["findings"]} >= {"reserved", "prefix"}
    status, body = page.call("POST", "/api/commands/save", {"record": weather(phrases={"en": ["stop now"]})})
    assert status == 422 and body["ok"] is False
    assert page.call("POST", "/api/commands/save", {"record": weather(action={"type": "core.stop", "params": {}})})[0] == 400
    status, body = page.call("POST", "/api/commands/save", {"record": weather(action={"type": "script.run", "params": {}})})
    assert status == 422 and any("registered script" in e for e in body["errors"])  # stage 4: scripts by registry id
    assert page.call("POST", "/api/commands/save", {"record": weather()})[1]["command_id"] == "weather"
    status, body = page.call("DELETE", "/api/commands/weather")
    assert status == 409 and body["effect"] == "Delete Weather?"
    assert page.call("DELETE", "/api/commands/weather", confirm=body["confirm"])[1] == {"ok": True}
    assert page.call("DELETE", "/api/commands/echo")[1] == {"error": "builtin"}
    assert page.call("PUT", "/api/commands/echo/enabled", {"enabled": False})[1]["ok"] is True
    assert page.editor._file.current.get("echo").enabled is False


def test_tests_and_translate_drafts_over_http(page: Http) -> None:
    assert page.call("POST", "/api/commands/test/text", {"text": "say that again"})[1]["command_id"] == "repeat"
    voice = page.call("POST", "/api/commands/test/voice", {})[1]
    assert voice["heard"] == "repeat" and voice["command_id"] == "repeat" and voice["confidence"] == 0.97
    drafts = page.call("POST", "/api/commands/translate/drafts", {"from": "it", "to": "en", "reverse": False, "explain": True})[1]["drafts"]
    assert drafts[0]["record"]["phrases"]["en"] == ["translate from italian"] and drafts[0]["errors"] == []
    assert page.call("POST", "/api/commands/translate/drafts", {"from": "en", "to": "en"})[0] == 400


def test_restore_over_http_asks_before_replacing(page: Http) -> None:
    records = page.editor._file.raw_records()
    next(r for r in records if r["id"] == "stop")["phrases"]["en"] = ["stop", "halt"]
    assert page.editor._file.save(records) == []
    status, body = page.call("POST", "/api/commands/restore", {})
    assert status == 409 and body["effect"] == "Replace stop?"
    assert page.call("POST", "/api/commands/restore", {}, confirm=body["confirm"])[1]["ok"] is True
    assert page.editor._file.current.get("stop").phrases["en"] == ("stop", "cancel")


# --- LLM suggestions for a language without shipped phrases (LNG-11) ----------------------------------


def shipped_or_none(language: str) -> dict[str, Any]:
    path = ROOT / "builtin" / f"{language}.yaml"
    return load_yaml_file(path).data if path.exists() else {}


@dataclass
class SuggestingLlm:
    answers: dict[str, str]
    calls: list[tuple[dict[str, str], str, str, str]] = field(default_factory=list)

    def suggest(self, texts: dict[str, str], source: str, target: str, kind: str) -> LlmSuggestion:
        self.calls.append((dict(texts), source, target, kind))
        return LlmSuggestion({key: self.answers[text] for key, text in texts.items() if text in self.answers})


@pytest.fixture
def unshipped(tmp_path: Path, recording_bus) -> CommandsEditorService:  # type: ignore[no-untyped-def]
    file = CommandsFile(tmp_path / "commands.yaml")
    file.load(builtin_commands(builtin("en"), "en", {}))
    vocabulary = lambda language, phrases: [PhraseIssue(p, ("xyz",)) for p in phrases if "xyz" in p]  # noqa: E731
    return CommandsEditorService(file, recording_bus.bus, language=lambda: "xx", builtin_set=shipped_or_none,
                                 readiness=lambda c: None, vocabulary=vocabulary)  # fmt: skip


def test_the_suggestion_source_is_english(unshipped: CommandsEditorService) -> None:
    listing = unshipped.listing()
    assert listing["builtin_set"] is False and listing["language"] == "xx"
    echo = next(c["record"] for c in listing["commands"] if c["record"]["id"] == "echo")
    assert unshipped.suggestion_source(echo) == ("en", ["echo", "sound check"])
    no_english = dict(echo, phrases={})
    assert unshipped.suggestion_source(no_english) == ("en", ["echo", "sound check"])  # the shipped English phrases
    translate = {"title": "T", "phrases": {}, "action": {"type": "llm.translate", "params": {"from": "it", "to": "xx"}}}
    assert unshipped.suggestion_source(translate) == ("en", ["translate from italian"])
    reverse = {"title": "T", "phrases": {}, "action": {"type": "llm.translate", "params": {"from": "xx", "to": "ru"}}}
    assert unshipped.suggestion_source(reverse) == ("en", ["translate into russian"])
    assert unshipped.suggestion_source({"title": "Weather tip", "action": {"type": "llm.answer"}}) == ("en", ["Weather tip"])
    assert unshipped.suggestion_source({"title": " ", "action": {"type": "llm.answer"}}) == ("en", [])


def test_suggested_phrases_pass_the_phrase_check_and_nothing_is_saved(unshipped: CommandsEditorService, recording_bus) -> None:  # type: ignore[no-untyped-def]
    """LNG-11: out-of-vocabulary suggestions are refused; only the user's save applies a phrase."""
    llm = SuggestingLlm({"echo": "eko", "sound check": "proba xyz"})
    settings = FakeSettings()
    backends = UiBackends(bus=recording_bus.bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
                          strings=lambda lang: {}, text=lambda key, lang: key, app_state=lambda: "idle",
                          missing=lambda: [], commands_editor=unshipped, llm_admin=llm)  # type: ignore[arg-type]  # fmt: skip
    server = UiServer(all_routes(UiApi(backends)), PageHub(recording_bus.bus, UiApi(backends)).serve, port=0)
    server.start()
    try:
        http_page = Http(server, unshipped)
        echo = next(c["record"] for c in unshipped.listing()["commands"] if c["record"]["id"] == "echo")
        status, body = http_page.call("POST", "/api/commands/suggest", {"record": echo})
        assert status == 200 and body["language"] == "xx" and body["error"] is None
        assert [(s["phrase"], s["source"], s["refused"]) for s in body["suggestions"]] == [
            ("eko", "echo", False), ("proba xyz", "sound check", True)]
        refused = body["suggestions"][1]["findings"]
        assert any(f["code"] == "unknown_words" and f["words"] == ["xyz"] for f in refused)
        assert llm.calls == [({"p0": "echo", "p1": "sound check"}, "en", "xx", "phrases")]
        assert unshipped._file.current.get("echo").phrases.get("xx") is None  # nothing applied
        assert http_page.call("POST", "/api/commands/suggest", {})[0] == 400
    finally:
        server.stop()


def test_unused_imports_are_real() -> None:
    assert CommandResult and CommandsChanged and EventBus and SessionClock and VoiceInput
