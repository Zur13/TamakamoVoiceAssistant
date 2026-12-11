# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Components and Languages pages (section 6.2, 6.7; DL-2, DL-6, DL-12, INS-5, LNG-1 ... LNG-6, LNG-9):
the admin over the real component manager, the profile's missing components, and the page API with
downloads from a local test server."""

import http.client
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tamakamo.commands.records import CommandsFile, builtin_commands
from tamakamo.components.admin import ComponentsAdminService
from tamakamo.contracts.components import ComponentInfo
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.files import load_yaml_file
from tamakamo.ui.api import UiApi, UiBackends
from tamakamo.ui.catalog_api import needed_components
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import UiServer
from tamakamo.ui.settings_api import all_routes
from test_components import manager, served_catalog  # noqa: F401 - the fixture is used by name
from test_ui import FakeSettings
from test_ui_settings import CueOutput

ROOT = Path(__file__).resolve().parents[1]


def info(cid: str, kind: str, languages: tuple[str, ...] = (), state: str = "not_installed", **kw: Any) -> ComponentInfo:
    base: dict[str, Any] = dict(id=cid, kind=kind, engine="e", languages=languages, download_bytes=100, installed_bytes=None,
                                licence_class="attribution", licence_spdx="MIT", licence_source="test", verified=True,
                                recommended=False, obsolete=False, needs_confirmation=False, available=True, hosts=("h",),
                                state=state, grammar=True if kind == "command_recognizer" else None)  # fmt: skip
    base.update(kw)
    return ComponentInfo(**base)


# --- what a profile still needs (LNG-4) ------------------------------------------------------------


def test_the_profile_lists_only_what_is_missing() -> None:
    infos = [
        info("vosk-en", "command_recognizer", ("en",), state="installed"),
        info("vosk-ru", "command_recognizer", ("ru",)),
        info("vosk-ru-big", "command_recognizer", ("ru",), grammar=False),  # no grammar: never for commands
        info("whisper-small", "data_recognizer", ("en", "ru")),
        info("whisper-turbo", "data_recognizer", ("en", "ru"), recommended=True),
        info("piper-en", "voice", ("en",), state="installed"),
        info("piper-ru-a", "voice", ("ru",)),
        info("piper-ru-b", "voice", ("ru",), recommended=True),
        info("silero", "vad", state="installed"),
        info("kws", "wake_kws"),
        info("kws-zh-en", "wake_kws", needs_confirmation=True),  # never proposed (DL-12)
    ]
    assert needed_components(infos, "en", ["en"], ["en"], {}) == ["whisper-turbo", "kws"]
    assert needed_components(infos, "ru", ["ru", "en"], ["en", "ru"], {}) == ["vosk-ru", "whisper-turbo", "piper-ru-b", "kws"]
    assert needed_components(infos, "ru", ["ru"], ["ru"], {"ru": "piper-ru-a"})[2] == "piper-ru-a"  # the chosen voice


# --- the admin over the real manager -------------------------------------------------------------------


def test_the_admin_shows_catalog_facts_and_installs(tmp_path: Path, served_catalog) -> None:  # type: ignore[no-untyped-def]  # noqa: F811
    admin = ComponentsAdminService(manager(served_catalog, tmp_path / "models"))
    infos = {c.id: c for c in admin.components()}
    vosk, voice = infos["vosk-small-xx"], infos["piper-xx-voice"]
    assert vosk.grammar is True and vosk.languages == ("xx",) and vosk.hosts == ("127.0.0.1",) and vosk.state == "not_installed"
    assert voice.needs_confirmation and voice.licence_class == "unknown" and voice.grammar is None
    plan = admin.plan(["piper-xx-voice"], [])
    assert not plan.ok and plan.reason == "needs_confirmation" and plan.needs_confirmation == ("piper-xx-voice",)
    assert admin.install(["silero-vad"], []).ok
    deadline = time.monotonic() + 30
    while admin.components()[1].state != "installed" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert {c.id: c.state for c in admin.components()}["silero-vad"] == "installed"
    assert admin.verify("silero-vad") == "installed"
    admin.delete("silero-vad")
    assert {c.id: c.state for c in admin.components()}["silero-vad"] == "not_installed"


# --- the pages over HTTP --------------------------------------------------------------------------------


@dataclass
class Rig:
    server: UiServer
    settings: FakeSettings
    commands: CommandsFile
    output: CueOutput
    events: list[dict[str, Any]] = field(default_factory=list)

    def call(self, method: str, path: str, body: Any = None, confirm: str | None = None) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=30)
        headers = {"X-Tamakamo-Token": self.server.token, "Content-Type": "application/json"}
        if confirm:
            headers["X-Tamakamo-Confirm"] = confirm
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        return response.status, data


@pytest.fixture
def rig(tmp_path: Path, served_catalog) -> Iterator[Rig]:  # type: ignore[no-untyped-def]  # noqa: F811
    bus = EventBus(SessionClock())
    settings, output = FakeSettings(), CueOutput()
    settings.data.update({"languages.command": "xx", "languages.data": ["xx"], "languages.output": ["xx"], "output.voices": {},
                          "languages.script_voices": {}, "components.models_dir": ""})  # fmt: skip
    commands = CommandsFile(tmp_path / "commands.yaml")
    builtin = load_yaml_file(ROOT / "builtin" / "en.yaml").data
    commands.load(builtin_commands(builtin, "en", {}) + [
        {"id": "translate_xx", "title": "Translate", "phrases": {"en": ["translate"]}, "enabled": True,
         "data": {"language": "xx", "mode": "required"}, "action": {"type": "llm.translate"}}])  # fmt: skip
    texts = {"confirm.language_remove": "Disable {commands}?", "confirm.component_delete": "Delete {component}?",
             "language.name.xx": "Xish"}  # fmt: skip
    mgr = manager(served_catalog, tmp_path / "models", bus)
    backends = UiBackends(
        bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
        strings=lambda lang: texts, text=lambda key, lang: texts.get(key, key), app_state=lambda: "idle",
        missing=lambda: [], output=output, components=ComponentsAdminService(mgr),  # type: ignore[arg-type]
        commands_using=commands.using_language, disable_commands=lambda ids: commands.set_enabled(ids, False),
    )  # fmt: skip
    api = UiApi(backends)
    hub = PageHub(bus, api)
    hub.start()
    server = UiServer(all_routes(api), hub.serve, port=0)
    server.start()
    try:
        yield Rig(server, settings, commands, output)
    finally:
        server.stop()
        hub.close()
        mgr.close()
        bus.close()


def test_components_page_reviews_then_downloads(rig: Rig) -> None:
    body = rig.call("GET", "/api/components")[1]
    assert {c["id"] for c in body["components"]} == {"vosk-small-xx", "silero-vad", "piper-xx-voice"} and body["latin"] is True
    status, plan = rig.call("POST", "/api/components/plan", {"ids": ["vosk-small-xx", "piper-xx-voice"], "confirmed": []})
    assert plan["ok"] is False and plan["reason"] == "needs_confirmation" and plan["needs_confirmation"] == ["piper-xx-voice"]
    assert [i["id"] for i in plan["items"]] == ["vosk-small-xx", "piper-xx-voice"] and plan["items"][0]["hosts"] == ["127.0.0.1"]
    status, plan = rig.call("POST", "/api/components/install", {"ids": ["vosk-small-xx", "piper-xx-voice"], "confirmed": []})
    assert plan["ok"] is False  # nothing starts without the licence confirmation
    status, plan = rig.call("POST", "/api/components/install", {"ids": ["vosk-small-xx", "piper-xx-voice"], "confirmed": ["piper-xx-voice"]})
    assert status == 200 and plan["ok"] is True
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        states = {c["id"]: c["state"] for c in rig.call("GET", "/api/components")[1]["components"]}
        if states["vosk-small-xx"] == states["piper-xx-voice"] == "installed":
            break
        time.sleep(0.1)
    assert states["vosk-small-xx"] == "installed"
    assert rig.call("POST", "/api/components/vosk-small-xx/verify", {})[1] == {"state": "installed"}
    assert rig.call("POST", "/api/components/vosk-small-xx/explode", {})[0] == 404
    status, body = rig.call("DELETE", "/api/components/vosk-small-xx")
    assert status == 409 and body["effect"] == "Delete vosk-small-xx?"
    assert rig.call("DELETE", "/api/components/vosk-small-xx", confirm=body["confirm"])[1] == {"state": "not_installed"}


def test_models_folder_must_be_latin_and_absolute(rig: Rig) -> None:
    assert rig.call("PUT", "/api/components/models_dir", {"path": "D:\\Модели"})[1]["error"] == "not_latin"  # INS-5
    assert rig.call("PUT", "/api/components/models_dir", {"path": "models"})[0] == 400
    assert rig.call("PUT", "/api/components/models_dir", {"path": "D:\\Tamakamo\\models"})[1]["restart_needed"] is True
    assert rig.settings.data["components.models_dir"] == "D:\\Tamakamo\\models"


def test_languages_offered_follow_the_catalog(rig: Rig) -> None:
    body = rig.call("GET", "/api/languages")[1]
    assert [o["code"] for o in body["options"]["command"]] == ["xx"]  # the grammar-capable recogniser (LNG-2)
    assert body["options"]["data"] == [] and [o["code"] for o in body["options"]["output"]] == ["xx"]
    assert body["names"]["xx"] == "Xish" and body["voice_options"]["xx"][0]["id"] == "piper-xx-voice"
    assert [c["id"] for c in body["missing"]] == ["vosk-small-xx", "silero-vad"]  # the voice needs a licence confirmation
    assert rig.call("PUT", "/api/languages", {"command": "zz"})[0] == 400  # not offered
    assert rig.call("PUT", "/api/languages", {"output": []})[0] == 400
    assert rig.call("PUT", "/api/languages", {"voices": {"xx": "silero-vad"}})[0] == 400  # not a voice
    body = rig.call("PUT", "/api/languages", {"voices": {"xx": "piper-xx-voice"}})[1]
    assert body["voices"] == {"xx": "piper-xx-voice"} and rig.settings.data["output.voices"] == {"xx": "piper-xx-voice"}
    assert rig.call("POST", "/api/languages/voices/piper-xx-voice/preview", {"language": "xx"})[0] == 404  # not installed


def test_removing_a_used_language_disables_its_commands_after_confirmation(rig: Rig) -> None:
    rig.settings.data["languages.data"] = ["xx", "en"]  # "en" is used by no command explicitly
    rig.settings.data["languages.output"] = ["xx"]

    def options(self: Any, infos: Any) -> dict[str, list[dict[str, Any]]]:
        return {k: [{"code": c, "name": c, "verified": True, "installed": True} for c in ("xx", "en")]
                for k in ("command", "data", "output")}  # fmt: skip

    from tamakamo.ui import catalog_api

    original = catalog_api.CatalogApi._options
    catalog_api.CatalogApi._options = options  # type: ignore[method-assign]
    try:
        status, body = rig.call("PUT", "/api/languages", {"data": ["en"]})
        assert status == 409 and body["effect"] == "Disable Translate?" and rig.settings.data["languages.data"] == ["xx", "en"]
        assert rig.call("PUT", "/api/languages", {"data": ["en"]}, confirm=body["confirm"])[0] == 200
        assert rig.settings.data["languages.data"] == ["en"]
        assert rig.commands.current.get("translate_xx").enabled is False  # disabled, not deleted (LNG-5)
        assert rig.call("PUT", "/api/languages", {"data": ["en", "xx"]})[0] == 200  # adding asks nothing
    finally:
        catalog_api.CatalogApi._options = original  # type: ignore[method-assign]


def test_a_new_command_language_gives_builtins_their_shipped_phrases(tmp_path: Path) -> None:
    """LNG-9: other commands and other languages' phrases stay as they are."""
    commands = CommandsFile(tmp_path / "commands.yaml")
    english = builtin_commands(load_yaml_file(ROOT / "builtin" / "en.yaml").data, "en", {})
    commands.load(english)
    russian = builtin_commands(load_yaml_file(ROOT / "builtin" / "ru.yaml").data, "ru", {})
    assert commands.add_builtin_phrases(russian, "ru")
    echo = commands.current.get("echo")
    assert echo.phrases["en"] == ("echo", "sound check") and echo.phrases["ru"]
    assert not commands.add_builtin_phrases(russian, "ru")  # nothing left to add


def test_a_command_model_found_outside_the_catalog_is_offered(rig: Rig) -> None:
    """Development: a model folder given at start (--prototype-models) serves a language the catalog lacks."""
    rig.server  # the rig's backends are reached through the API object below
    from tamakamo.ui import catalog_api

    api = next(r[2].__self__ for r in rig.server._router._routes if r[0] == "GET" and r[1].pattern == "^/api/languages$")
    api.b.local_languages = lambda kind: ["ru", "xx"] if kind == "command_recognizer" else []
    options = rig.call("GET", "/api/languages")[1]["options"]["command"]
    assert [(o["code"], o["installed"], o["verified"]) for o in options] == [("ru", True, False), ("xx", True, False)]
    assert rig.call("PUT", "/api/languages", {"command": "ru"})[0] == 200
    assert catalog_api  # the module under test


# --- voices for output languages (LNG-6) ----------------------------------------------------------------


def test_an_output_language_takes_the_first_installed_voice() -> None:
    from tamakamo.core.languages import voices_to_assign

    infos = [info("piper-en", "voice", ("en",), state="installed"), info("piper-ru-a", "voice", ("ru",)),
             info("piper-ru-b", "voice", ("ru",), state="installed"), info("piper-ru-c", "voice", ("ru",), state="installed"),
             info("vosk-ru", "command_recognizer", ("ru",), state="installed")]  # fmt: skip
    assert voices_to_assign(infos, ["en", "ru", "it"], {"en": "piper-en"}) == {"ru": "piper-ru-b"}
    assert voices_to_assign(infos, ["en", "ru"], {"en": "piper-en", "ru": "piper-ru-a"}) == {}  # a choice stays
    assert voices_to_assign(infos, ["it"], {}) == {}  # nothing installed: a missing component instead


def test_adding_an_output_language_assigns_its_installed_voice_at_once(tmp_path: Path) -> None:
    """2026-12-11: Russian was an output language with its voice installed but not chosen; the page
    showed the voice as chosen and every Russian answer was "not ready"."""

    class Admin:
        def components(self) -> list[ComponentInfo]:
            return [info("piper-en", "voice", ("en",), state="installed"), info("piper-ru", "voice", ("ru",), state="installed"),
                    info("vosk-en", "command_recognizer", ("en",), state="installed")]  # fmt: skip

        def models_dir(self) -> str:
            return ""

    bus = EventBus(SessionClock())
    settings = FakeSettings()
    settings.data.update({"languages.command": "en", "languages.data": ["en"], "languages.output": ["en"],
                          "output.voices": {"en": "piper-en"}, "languages.script_voices": {}})  # fmt: skip
    backends = UiBackends(bus=bus, settings=settings, update_settings=settings.update,  # type: ignore[arg-type]
                          strings=lambda lang: {}, text=lambda key, lang: key, app_state=lambda: "idle",
                          missing=lambda: [], components=Admin())  # fmt: skip
    api = UiApi(backends)
    server = UiServer(all_routes(api), PageHub(bus, api).serve, port=0)
    server.start()
    try:
        page = Rig(server, settings, None, None)  # type: ignore[arg-type]
        body = page.call("PUT", "/api/languages", {"output": ["en", "ru"]})[1]
        assert settings.data["output.voices"] == {"en": "piper-en", "ru": "piper-ru"} and body["voices"]["ru"] == "piper-ru"
    finally:
        server.stop()
        bus.close()
