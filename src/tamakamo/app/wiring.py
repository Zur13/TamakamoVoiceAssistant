# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Composition root: ordered start-up, provider wiring, application state (D1, section 6.1 step 4, RUN-1).

Only this package knows every module. ``App.start`` builds them in order: clock, bus, log, settings,
localisation, consents and registry, components, platform services, history, LLM, commands, output,
input. Listening starts only once the minimum (microphone, command recogniser, VAD, wake detector) is
installed (FRS-12); otherwise the state is ``not_configured`` and everything else works.
"""

import importlib.metadata
import logging
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tamakamo.app.ducking import DuckingDriver
from tamakamo.commands.actions import ActionRegistry, BuiltinActions, LlmEnvironment
from tamakamo.commands.dispatcher import Dispatcher
from tamakamo.commands.records import CommandRecord, CommandsFile, builtin_commands
from tamakamo.commands.scripts import ScriptRegistry, ScriptRunner, ScriptsFile, checksum_state
from tamakamo.components.catalog import Catalog, CatalogError, load_catalog
from tamakamo.components.manager import ComponentManager
from tamakamo.contracts.events import (
    AppState,
    InputState,
    PlatformCommand,
    RequestCancel,
    RequestFinished,
    RequestStageChanged,
    SettingsChanged,
    CommandsChanged,
    ComponentStateChanged,
    SpeechState,
)
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import SessionClock
from tamakamo.core.consents import FileConsentStore
from tamakamo.core.files import FileError, load_yaml_file
from tamakamo.core.languages import english_name, voices_to_assign
from tamakamo.core.locale import Locales
from tamakamo.core.log import AppLog, LogHandler
from tamakamo.core.paths import AppPaths, expand_path
from tamakamo.core.registry import ProviderRegistry
from tamakamo.core.responses import ResponseFiles
from tamakamo.core.settings import SettingsStore
from tamakamo.history import HistoryFile
from tamakamo.input.echo import EchoStage, echo_by_default, echo_wanted
from tamakamo.input.echo_delay import EchoPlacements
from tamakamo.input.gpu_probe import GpuProbe, ProbeVersions
from tamakamo.input.pipeline import Engines, PhraseCommandDataPipeline
from tamakamo.input.providers import dtw, sherpa_kws, silero, speex, vosk
from tamakamo.input.providers.faster_whisper import recognizer as whisper
from tamakamo.input.service import InputContext, TextInput, VoiceInput
from tamakamo.input.sources import WasapiSource
from tamakamo.llm import LlmService
from tamakamo.llm.providers import lmstudio
from tamakamo.output.player import Player
from tamakamo.output.providers.piper import PiperSynthesizer, voice_from_setting
from tamakamo.output.speech import SpeechSink
from tamakamo.platform.audiohost import DeviceWatcher, PortAudioHost
from tamakamo.platform.autostart import WindowsAutostart
from tamakamo.platform.hotkeys import WindowsHotkeys
from tamakamo.platform.instance import open_uri
from tamakamo.platform.otheraudio import SystemOtherAudio
from tamakamo.platform.process import JobProcessRunner
from tamakamo.platform.system import WindowsSystemProbe
from tamakamo.platform.tray import WindowsTray
from tamakamo.app import pages
from tamakamo.core.wizard import WizardProgress
from tamakamo.commands.editor import CommandsEditorService
from tamakamo.components.admin import ComponentsAdminService
from tamakamo.input.phrases import VocabularyPhraseChecker
from tamakamo.llm.admin import LlmPageAdmin
from tamakamo.input.samples import SampleStore
from tamakamo.ui.api import UI_LANGUAGES, UiApi, UiBackends
from tamakamo.ui.hub import PageHub
from tamakamo.ui.server import DEFAULT_PORT, UiServer
from tamakamo.ui.settings_api import all_routes

log = logging.getLogger(__name__)

ModelLocator = Callable[[str, str | None], list[Path]]
"""(component kind, app language or None) -> installed component folders, preferred first."""


@dataclass
class AppOptions:
    paths: AppPaths
    catalog_file: Path | None = None
    models_dir: Path | None = None
    models: ModelLocator | None = None
    audio_source: Any = None
    player: Any = None
    other_audio: Any = None
    hotkeys: bool = True
    watch_devices: bool = True
    ui: bool = False
    """The local pages (D5); the entry point turns them on."""
    ui_port: int = DEFAULT_PORT
    tray: bool = False
    autostart_command: str | None = None
    """Command line for the ``Run`` value (INS-9); None: autostart is not offered."""
    extra: dict[str, Any] = field(default_factory=dict)


def catalog_locator(catalog: Catalog, store: ComponentManager) -> ModelLocator:
    def locate(kind: str, language: str | None) -> list[Path]:
        out = []
        for component in catalog.by_kind(kind):
            if language is not None and language not in component.app_languages:
                continue
            path = store.path(component.id)
            if path is not None:
                out.append(path)
        return out

    return locate


class AppStateTracker:
    """Application state (section 7, RUN-1) assembled from input, requests and speech."""

    def __init__(self, bus: EventBus, configured: Callable[[], bool]) -> None:
        self._bus = bus
        self._configured = configured
        self._input = InputState("idle", "ok", False)
        self._open: set[str] = set()
        self._speaking = False
        self._state: str | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._bus.subscribe(
            "app-state",
            {"input.state": self._on_input, "request.stage": self._on_stage, "request.finished": self._on_finished,
             "speech.state": self._on_speech},  # fmt: skip
        )
        self.refresh()

    def _on_input(self, event: InputState) -> None:
        self._input = event
        self.refresh()

    def _on_stage(self, event: RequestStageChanged) -> None:
        if event.stage == "working":
            self._open.add(event.request_id)
            self.refresh()

    def _on_finished(self, event: RequestFinished) -> None:
        self._open.discard(event.request_id)
        self.refresh()

    def _on_speech(self, event: SpeechState) -> None:
        self._speaking = event.speaking
        self.refresh()

    def current(self) -> str:
        if not self._configured():
            return "not_configured"
        event = self._input
        if event.paused:
            return "paused"
        if event.mic == "busy":
            return "mic_busy"
        if event.mic == "no_signal":
            return "no_signal"
        if event.mic == "lost":
            return "error"
        if event.state != "idle":
            return event.state
        if self._open:
            return "speaking" if self._speaking else "processing"
        return "idle"

    def refresh(self) -> None:
        with self._lock:
            state = self.current()
            if state == self._state:
                return
            self._state = state
        self._bus.publish(AppState(state, "microphone" if state == "error" else None))  # type: ignore[arg-type]


class App:
    """The running app. Fields are public for the console, tests and (stage 3) the UI."""

    def __init__(self, options: AppOptions) -> None:
        self.options = options
        self.paths = options.paths
        self.voice: VoiceInput | None = None
        self.text: TextInput | None = None
        self.ui: UiServer | None = None
        self.tray: WindowsTray | None = None
        self.hotkeys: WindowsHotkeys | None = None
        self.exited = threading.Event()
        self.wizard = WizardProgress(options.paths.wizard_file)
        self.ui_api: UiApi | None = None
        self._closers: list[Callable[[], None]] = []
        self._input_lock = threading.RLock()
        self._echo_lock = threading.Lock()  # never held with the input lock: device changes hold PortAudio's
        self._echo_on: bool | None = None
        self.echo_placements = EchoPlacements(options.paths.echo_file)
        self._source: Any = None
        self._echo: EchoStage | None = None
        self._pipeline: Any = None
        self._engines: Any = None
        self._input_timer: threading.Timer | None = None
        self._stopping = False

    # --- start-up -----------------------------------------------------------------------------------

    def start(self) -> None:
        _disable_onnx_telemetry()  # before any model loads
        paths, opts = self.paths, self.options
        self.clock = SessionClock()
        self.bus = EventBus(self.clock)
        self._closers.append(self.bus.close)
        self.settings = SettingsStore(paths.settings_file, self.bus)
        self.settings.load()
        get = self.settings.get
        self.log = AppLog(paths.logs_dir, self.clock, log_text=lambda: bool(get("privacy.log_text", False)))
        self.log.attach(self.bus)
        handler = LogHandler(self.log)
        logging.getLogger("tamakamo").addHandler(handler)
        logging.getLogger("tamakamo").setLevel(logging.INFO)
        self._closers.append(lambda: logging.getLogger("tamakamo").removeHandler(handler))

        self.locales = Locales(paths.locales_dir, paths.user_locales_dir)
        self.locales.load()
        self.responses = ResponseFiles(paths.responses_dir, paths.user_responses_file,
                                       default_mode=lambda: str(get("responses.mode", "words")))  # fmt: skip
        self.responses.load()
        self.consents = FileConsentStore(paths.consents_file)
        self.registry = ProviderRegistry(self.consents, offline_only=lambda: bool(get("privacy.offline_only", True)))

        catalog_file = opts.catalog_file or paths.catalog_file
        try:
            self.catalog = load_catalog(catalog_file) if catalog_file.is_file() else Catalog(())
        except CatalogError as exc:
            log.error("catalog invalid: %d problems", len(exc.problems))
            self.catalog = Catalog(())
        models_dir = opts.models_dir or expand_path(str(get("components.models_dir")))
        versions = {"ctranslate2": _version("ctranslate2")}
        self.components = ComponentManager(self.catalog, models_dir, bus=self.bus, engine_versions=versions)
        self._closers.append(self.components.close)
        self.models: ModelLocator = opts.models or catalog_locator(self.catalog, self.components)

        # Volumes a crash left lowered come back first (section 6.1 step 4).
        self.other_audio = opts.other_audio or SystemOtherAudio(paths.ducking_file)
        self.other_audio.recover()
        if opts.other_audio is None:
            self._closers.append(self.other_audio.close)
        self.process_runner = JobProcessRunner()
        self.system = WindowsSystemProbe(lambda: models_dir)
        self.audio_host = PortAudioHost(self.bus)
        if opts.watch_devices:
            self.watcher = DeviceWatcher(lambda kind, default_changed: self.audio_host.reinitialize(kind, default_changed))
            self.watcher.start()
            self._closers.append(self.watcher.close)

        self.history = HistoryFile(paths.history_file, self.bus, enabled=bool(get("history.enabled", True)),
                                   save_to_disk=bool(get("history.save_to_disk", True)),
                                   max_entries=int(get("history.max_entries", 1000)))  # fmt: skip
        self._closers.append(self.history.close)

        self._start_llm()
        self._start_commands()
        self._assign_voices()
        self._start_output()
        self._start_input_safely()

        self.app_state = AppStateTracker(self.bus, configured=lambda: self.voice is not None)
        self.app_state.start()
        self.ducking = DuckingDriver(self.bus, self.other_audio, get, self._app_output_device)
        self.ducking.start()
        self._closers.append(self.ducking.close)
        self.bus.subscribe("app", {
            "platform.command": self._on_platform_command,
            "app.state": lambda e: self.tray.show_state(e.state) if self.tray else None,
            "settings.changed": self._on_settings,
            "component.state": self._on_component_state,
        })  # fmt: skip
        if opts.hotkeys:
            self.hotkeys = WindowsHotkeys(self.bus)
            for action in ("stop", "pause_listening"):
                reason = self.hotkeys.bind(action, str(get(f"hotkeys.{action}", "")))
                if reason is not None:
                    log.warning("hotkey for %s not active (%s)", action, reason)
            self._closers.append(self.hotkeys.close)
        if opts.ui:
            self._start_ui()
        if opts.tray:
            self.tray = WindowsTray(self.bus, label=lambda key: self.locales.text(key, self.ui_language()),
                                    paused=lambda: bool(self.voice is not None and self.voice.paused))  # fmt: skip
            self.tray.show_state(self.app_state.current())  # type: ignore[arg-type]
            self._closers.append(self.tray.close)
        log.info("app started; listening: %s", self.voice is not None)

    def _start_llm(self) -> None:
        get = self.settings.get
        self.registry.register(lmstudio.DESCRIPTOR, lmstudio.make_factory(None))
        llm_settings = dict(get("llm.settings", {}) or {})
        try:
            provider = self.registry.create("llm", str(get("llm.provider", "lmstudio")), llm_settings)
        except Exception as exc:  # noqa: BLE001 - without an LLM the other commands work (FRS-13)
            log.warning("LLM provider not created (%s)", type(exc).__name__)
            self.llm = None
            return
        context = int(llm_settings.get("context_length", 8192))
        self.llm = LlmService(provider, str(get("llm.model", "")), context, bus=self.bus,
                              recognition_hint=lambda: bool(get("llm.prompt.recognition_hint", True)))  # fmt: skip
        self._closers.append(self.llm.close)
        if get("llm.model"):
            threading.Thread(target=self.llm.ensure_ready, name="llm-ready", daemon=True).start()

    def _recreate_llm_provider(self) -> None:
        """A new address or context length: the provider is created again; the service stays."""
        get = self.settings.get
        llm_settings = dict(get("llm.settings", {}) or {})
        try:
            provider = self.registry.create("llm", str(get("llm.provider", "lmstudio")), llm_settings)
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM provider not created (%s)", type(exc).__name__)
            return
        context = int(llm_settings.get("context_length", 8192))
        if self.llm is None:
            log.info("LLM provider created; LLM commands follow after a restart")
            return
        self.llm.set_provider(provider, context)
        if get("llm.model"):
            threading.Thread(target=self.llm.ensure_ready, name="llm-ready", daemon=True).start()

    def ui_language(self) -> str:
        language = str(self.settings.get("ui.language", "en"))
        return language if language in UI_LANGUAGES else "en"

    def missing_minimum(self) -> list[str]:
        """FRS-12: component kinds listening still needs (the microphone is a state, not a component)."""
        language = str(self.settings.get("languages.command", "en"))
        missing = [kind for kind, lang in (("vad", None), ("command_recognizer", language)) if not self.models(kind, lang)]
        if not self.models("wake_embedding", None) and not self.models("wake_kws", None):
            missing.append("wake_kws")
        return missing

    def echo_device(self) -> dict[str, Any]:
        """Echo cancellation for the output device in use: what the user chose, what "auto" gives, and
        what applies (RUN-11)."""
        get = self.settings.get
        name = self.player.device().name
        form = self.audio_host.output_form(name) if name else ""
        choice = (get("audio.echo_devices", {}) or {}).get(name, "auto")
        microphone = str(getattr(self._source, "device", "") or "")
        return {"name": name, "form": form, "choice": choice, "automatic": echo_by_default(form),
                "on": echo_wanted(str(get("audio.echo_canceller", "speex")), choice, form),
                "delay_ms": self.echo_placements.get(microphone, name).delay_ms}  # fmt: skip

    def _apply_echo(self) -> None:
        """Follow the output device and the settings: the canceller runs only where there is an echo."""
        with self._echo_lock:
            if self._echo is None:
                return
            wanted = self.echo_device()["on"]
            if wanted == self._echo_on:
                return
            canceller = speex.create(self.paths.speexdsp_dll) if wanted else None
            self._echo.set_canceller(canceller)
            self._echo_on = wanted
        log.info("echo cancellation %s for the output device in use", "on" if wanted else "off")

    def _start_ui(self) -> None:
        """The local pages: server, live updates and the page API over the admin ports (D5)."""
        autostart = None
        if self.options.autostart_command is not None:
            command = self.options.autostart_command
            autostart = WindowsAutostart(lambda: command)
        commands = lambda: [(c.id, c.title) for c in self.commands_file.current.commands if c.enabled]  # noqa: E731
        backends = UiBackends(
            bus=self.bus, settings=self.settings, update_settings=self.settings.update,
            strings=self.locales.table, text=lambda key, language: self.locales.text(key, language),
            app_state=self.app_state.current, missing=self.missing_minimum,
            input=self.voice, output=self.speech, commands=self.dispatcher, command_list=commands,
            submit_text=self.text.submit if self.text is not None else None,
            history=self.history, autostart=autostart, open_uri=open_uri,
            audio_devices=self.audio_host.devices, echo_device=self.echo_device, other_audio_error=self.other_audio.last_error,
            hotkey_binding=self.hotkeys.binding if self.hotkeys is not None else None,
            bind_hotkey=self.hotkeys.bind if self.hotkeys is not None else None,
            log_tail=self.log.tail, system_check=lambda: pages.system_check(self),
            diagnostics=lambda: pages.diagnostics(self), about=lambda: pages.about(self),
            llm_admin=LlmPageAdmin(lambda: self.llm, lambda: self.llm.provider if self.llm is not None else None),
            responses=self.responses, user_sounds=lambda: pages.user_sounds(self),
            save_user_sound=lambda name, data: pages.save_user_sound(self, name, data),
            components=ComponentsAdminService(self.components), commands_using=self.commands_file.using_language,
            disable_commands=self._disable_commands, commands_editor=self._commands_editor(),
            scripts_admin=self._scripts_admin(),
            wizard=self.wizard, shipped_sets=self._shipped_sets, local_languages=self._local_languages,
        )  # fmt: skip
        api = UiApi(backends)
        self.ui_api = api
        hub = PageHub(self.bus, api, level=lambda: self.voice.level() if self.voice is not None else None)
        hub.start()
        self._closers.append(hub.close)
        self.ui = UiServer(all_routes(api), hub.serve, port=self.options.ui_port)
        try:
            self.ui.start()
        except OSError as exc:
            log.warning("pages not served (%s)", type(exc).__name__)
            self.ui = None
            return
        self._closers.append(self.ui.stop)

    def open_page(self, path: str) -> bool:
        """Open the main screen (``/``) or the settings (``/settings``) in the default browser."""
        if self.ui is None:
            log.info("pages are not served; nothing to open")
            return False
        return open_uri(self.ui.url(path))

    def file_errors(self) -> list[FileError]:
        """Errors of the hand-editable files at the last load (CMD-2, D6): each with file and line."""
        files = [getattr(self, name, None) for name in ("settings", "commands_file", "scripts", "responses")]
        return [error for f in files if f is not None for error in f.errors]

    def _builtin_set(self, language: str) -> dict[str, Any]:
        path = self.paths.builtin_dir / f"{language}.yaml"
        return load_yaml_file(path).data if path.is_file() else {}

    def _start_commands(self) -> None:
        get = self.settings.get
        language = str(get("languages.command", "en"))
        self.builtin = self._builtin_set(language)
        english = self._builtin_set("en")
        titles = {cid: self.locales.text(f"command.title.{cid}", str(get("ui.language", "en"))) for cid in
                  ("echo", "question", "repeat", "explain", "stop")}  # fmt: skip
        self.commands_file = CommandsFile(self.paths.commands_file)
        self.commands_file.load(builtin_commands(self.builtin, language, titles))
        self.commands_file.add_builtin_phrases(builtin_commands(self.builtin, language, titles), language)  # LNG-9
        self._retitle_builtins()  # also when the interface language changed while the app was not running
        self.scripts = ScriptsFile(self.paths.scripts_file)
        self.scripts.load()
        self.script_runner = ScriptRunner(self.process_runner)
        prompts = {**english.get("prompts", {}), **self.builtin.get("prompts", {})}
        env = None
        if self.llm is not None:
            env = LlmEnvironment(
                service=self.llm,
                output_languages=lambda: list(get("languages.output", ["en"])),
                primary_data=lambda: (get("languages.data", ["en"]) or ["en"])[0],
                script_voices=lambda: dict(get("languages.script_voices", {}) or {}),
                prompts=lambda: prompts,
                english_name=english_name,
                commands=lambda: self.commands_file.current,
            )
        self.actions = ActionRegistry([BuiltinActions(env, self.scripts, self.script_runner)])
        self.dispatcher = Dispatcher(
            self.bus, lambda: self.commands_file.current, self.actions, self.history, self.script_runner,
            primary_data=lambda: (get("languages.data", ["en"]) or ["en"])[0],
            readiness=self._readiness,
            ui_language=lambda: str(get("ui.language", "en")),
            history_enabled=lambda: bool(get("history.enabled", True)),
        )  # fmt: skip
        self.dispatcher.start()
        self._closers.append(lambda: self.script_runner.kill_all("exit"))
        self.text = TextInput(self.bus)

    def _readiness(self, command: CommandRecord) -> str | None:
        """CMD-7: what a command lacks: ``no_provider`` (LLM), ``no_voice:<language>`` (no voice for the
        answer language), ``no_script`` (not registered) or ``script_changed`` (changed or missing since
        confirmation, CMD-15)."""
        get = self.settings.get
        if command.action_type.startswith("llm.") and (self.llm is None or not get("llm.model")):
            return "no_provider"
        speaks = command.speak and command.action_type != "core.stop"
        if command.action_type == "script.run":
            script = self.scripts.get(str(command.params.get("script", "")))
            if script is None:
                return "no_script"
            if checksum_state(script) is not None:
                return "script_changed"
            speaks = speaks and script.output == "say" and command.params.get("run", "foreground") != "background"
        primary_out = (get("languages.output", ["en"]) or ["en"])[0]
        if speaks:
            answer = command.answer_language((get("languages.data", ["en"]) or ["en"])[0], primary_out)
            if self._voice_for(answer) is None:
                return f"no_voice:{answer}"  # the page names the language (CMD-7)
        return None

    def _voice_for(self, language: str) -> str | None:
        voices = self.settings.get("output.voices", {}) or {}
        return voice_from_setting(voices.get(language)) if language in voices else None

    def _app_output_device(self) -> str | None:
        """The endpoint the player uses if it is not the Windows default output device (section 6.14)."""
        try:
            status = self.player.device()
        except Exception:  # noqa: BLE001 - no device yet
            return None
        return None if status.follows_default or status.missing or not status.name else status.name

    def _start_output(self) -> None:
        get = self.settings.get
        self.player = self.options.player or Player(self.audio_host, lambda: get("audio.output_device", "auto"),
                                                    clock=self.clock, on_device_change=lambda _: self._apply_echo())  # fmt: skip
        if self.options.player is None:
            self.audio_host.subscribe(self.player)
            self._closers.append(self.player.close)
        voices = lambda: [v for v in (voice_from_setting(x) for x in (get("output.voices", {}) or {}).values()) if v]  # noqa: E731
        self.synthesizer = PiperSynthesizer(self.components, voices)
        self.speech = SpeechSink(
            self.bus, self.synthesizer, self.player, self.responses, self.clock,
            voice_for=self._voice_for,
            primary_output=lambda: (get("languages.output", ["en"]) or ["en"])[0],
            cue_setting=lambda name: (bool(get(f"cues.{name}.enabled", True)), str(get(f"cues.{name}.sound", "") or "")),
            cue_volume=lambda: float(get("cues.volume", 0.5)),
            wake_phrase=lambda: str(get("wake.phrase", "")),
            user_sounds=self.paths.user_sounds_dir,
        )  # fmt: skip
        self.speech.start()
        self._closers.append(self.speech.close)

    def _start_input(self) -> None:
        """FRS-12: listening needs a microphone, a command recogniser, VAD and a wake detector."""
        get = self.settings.get
        language = str(get("languages.command", "en"))
        vad_dirs = self.models("vad", None)
        command_dirs = self.models("command_recognizer", language)
        embedding_dirs = self.models("wake_embedding", None)
        kws_dirs = self.models("wake_kws", None)
        if not vad_dirs or not command_dirs or not (embedding_dirs or kws_dirs):
            log.warning("listening not started: the minimum components are missing (FRS-12)")
            return
        detectors = []
        if embedding_dirs:
            detectors.append(dtw.create({}, embedding_dirs[0], self.paths.wake_samples_dir))
        if kws_dirs:
            gigaspeech = next((d for d in kws_dirs if "zh" not in d.name.lower()), kws_dirs[0])
            zh_en = next((d for d in kws_dirs if "zh" in d.name.lower()), None)
            detectors.append(sherpa_kws.create({}, gigaspeech, zh_en))
        guard = dict((get("input.pipeline_settings", {}) or {}).get("command_guard", {}) or {})
        recognizer = vosk.create(guard, command_dirs[0])
        data = self._data_recognizer()
        engines = Engines(silero.create({}, vad_dirs[0]), silero.create({}, vad_dirs[0]), detectors, recognizer, data)
        if self._source is None:  # the microphone and the echo stage live as long as the app (they are registered)
            self._source = self.options.audio_source or WasapiSource(self.audio_host, lambda: get("audio.input_device", "auto"))
            with self._echo_lock:
                self._echo_on = self.echo_device()["on"]
                canceller = speex.create(self.paths.speexdsp_dll) if self._echo_on else None
                self._echo = EchoStage(self._source, self.clock, canceller, placements=self.echo_placements)
            if hasattr(self.player, "subscribe"):
                self.player.subscribe(self._echo)
            self._closers.append(self._stop_input)
        source, echo = self._source, self._echo
        assert echo is not None
        trap = list(self.builtin.get("trap_words", [])) + list(guard.get("trap_words", []) or [])
        pipeline = PhraseCommandDataPipeline(get("input.pipeline_settings", {}) or {}, engines)
        ctx = InputContext(
            phrases=self.dispatcher, components=self.components, providers=self.registry, events=self.bus, llm=self.llm,
            language=lambda: str(get("languages.command", "en")), trap_words_source=lambda: trap,
            mic_state=lambda: self.voice.mic if self.voice else "ok", engines=lambda: engines,
        )  # fmt: skip
        self.voice = VoiceInput(self.bus, source, echo, pipeline, ctx, samples=SampleStore(self.paths.wake_samples_dir),
                                echo_setting=lambda: str(get("audio.echo_canceller", "speex")),
                                echo_wanted=lambda: bool(self._echo_on))  # fmt: skip
        if hasattr(source, "_on_state"):
            source._on_state = self.voice.on_mic_state
        self._pipeline = pipeline
        self._engines = engines
        self.voice.start()

    def _stop_input(self) -> None:
        with self._input_lock:
            voice, pipeline = self.voice, self._pipeline
            self.voice, self._pipeline = None, None
        if voice is not None:
            voice.close()
        if pipeline is not None:
            pipeline.close()

    def restart_input(self, reason: str) -> None:
        """Build listening again with the current settings and components: a new command language
        (section 6.7) or a listening component installed or removed (FRS-12). Models load again; the
        microphone and the echo canceller stay."""
        with self._input_lock:
            if self._stopping:
                return
            self._stop_input()
            self._start_input_safely()
            if self.ui_api is not None:
                self.ui_api.b.input = self.voice
        log.info("listening rebuilt (%s); listening: %s", reason, self.voice is not None)
        if getattr(self, "app_state", None) is not None:
            self.app_state.refresh()

    def _start_input_safely(self) -> None:
        try:
            self._start_input()
        except Exception:  # noqa: BLE001 - a model that fails to load leaves the app not configured
            log.exception("listening could not be started")
            self.voice = None

    def no_models_installed(self) -> bool:
        """A new installation, also one that found the settings of an earlier run."""
        kinds = ("vad", "command_recognizer", "wake_embedding", "wake_kws", "data_recognizer", "voice")
        return not any(self.models(kind, None) for kind in kinds)

    def _restart_input_soon(self, reason: str, delay_s: float = 1.5) -> None:
        """Several components installed in a row give one rebuild."""
        with self._input_lock:
            if self._input_timer is not None:
                self._input_timer.cancel()
            self._input_timer = threading.Timer(delay_s, self.restart_input, args=(reason,))
            self._input_timer.daemon = True
            self._input_timer.start()

    def _commands_editor(self) -> CommandsEditorService:
        """The Commands page (CMD-1 ... CMD-7); the vocabulary check uses the live command recogniser."""
        get = self.settings.get

        def recognizer(language: str) -> Any:
            engines = self._engines
            if self.voice is None or engines is None or language != str(get("languages.command", "en")):
                return None
            return engines.recognizer

        def name(code: str) -> str:
            text = self.locales.text(f"language.name.{code}", self.ui_language())
            return code if text == f"language.name.{code}" else text

        checker = VocabularyPhraseChecker(recognizer)
        return CommandsEditorService(
            self.commands_file, self.bus, language=lambda: str(get("languages.command", "en")),
            builtin_set=self._builtin_set, readiness=self._readiness, vocabulary=checker.check,
            title=lambda key, values: self.locales.text(key, self.ui_language(), **values), language_name=name,
        )  # fmt: skip

    def _local_languages(self, kind: str) -> list[str]:
        """Languages whose ``kind`` model the locator finds, catalog or not (``--prototype-models``)."""
        from tamakamo.core.languages import known_languages

        return [code for code in known_languages() if self.models(kind, code)]

    def _scripts_admin(self) -> ScriptRegistry:
        """CMD-11, CMD-15: the registry on the Commands page; a change re-reads the commands' readiness."""

        def users() -> list[tuple[str, str]]:
            return [(c.id, str(c.params.get("script", ""))) for c in self.commands_file.current.commands
                    if c.action_type == "script.run"]  # fmt: skip

        return ScriptRegistry(self.scripts, self.script_runner, commands=users,
                              changed=lambda: self.bus.publish(CommandsChanged(self.commands_file.version)))  # fmt: skip

    def _shipped_sets(self) -> dict[str, list[str]]:
        """FRS-4: languages with shipped built-in phrases and with shipped responses."""
        folder = self.paths.builtin_dir
        commands = sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []
        return {"commands": commands, "responses": self.responses.languages()}

    def _disable_commands(self, command_ids: list[str]) -> None:
        if not self.commands_file.set_enabled(command_ids, False):
            self.bus.publish(CommandsChanged(self.commands_file.version))
            log.info("%d commands disabled with their language (LNG-5)", len(command_ids))

    def _assign_voices(self) -> None:
        """LNG-6: an output language without a chosen voice gets the first installed voice for it, so a
        language never looks covered on the Languages page while its answers have no voice."""
        get = self.settings.get
        voices = dict(get("output.voices", {}) or {})
        try:
            infos = ComponentsAdminService(self.components).components()
        except Exception:  # noqa: BLE001 - a broken catalog leaves the choice to the page
            log.exception("voice assignment skipped")
            return
        added = voices_to_assign(infos, list(get("languages.output", ["en"]) or []), voices)
        if added and self.settings.update({"output.voices": {**voices, **added}}) == []:
            log.info("voices assigned to output languages: %s", ", ".join(f"{k}={v}" for k, v in sorted(added.items())))

    def _retitle_builtins(self) -> None:
        """AC-18: a built-in command whose title is still a shipped one follows the interface language;
        a title the user changed stays."""
        commands_file = getattr(self, "commands_file", None)
        if commands_file is None:
            return
        ids = ("echo", "question", "repeat", "explain", "stop")
        languages = [info.language for info in self.locales.languages()]
        shipped = {cid: {self.locales.text(f"command.title.{cid}", code) for code in languages} for cid in ids}
        wanted = {cid: self.locales.text(f"command.title.{cid}", self.ui_language()) for cid in ids}
        records = commands_file.raw_records()
        changed = False
        for record in records:
            cid = record.get("id")
            if record.get("builtin") and cid in wanted and record.get("title") in shipped[cid] and record.get("title") != wanted[cid]:
                record["title"] = wanted[cid]
                changed = True
        if changed and commands_file.save(records) == []:
            self.bus.publish(CommandsChanged(commands_file.version))

    def _change_command_language(self) -> None:
        """LNG-9: built-in commands get the shipped phrases of the new language; listening is rebuilt
        with that language's recogniser and trap words."""
        get = self.settings.get
        language = str(get("languages.command", "en"))
        self.builtin = self._builtin_set(language)
        titles = {cid: self.locales.text(f"command.title.{cid}", self.ui_language()) for cid in
                  ("echo", "question", "repeat", "explain", "stop")}  # fmt: skip
        if self.commands_file.add_builtin_phrases(builtin_commands(self.builtin, language, titles), language):
            self.bus.publish(CommandsChanged(self.commands_file.version))
        self.restart_input("command language")

    def _on_component_state(self, event: ComponentStateChanged) -> None:
        component = self.catalog.get(event.component_id)
        if component is not None and component.kind == "voice" and event.state == "installed":
            self._assign_voices()
        kinds = ("vad", "command_recognizer", "wake_embedding", "wake_kws", "data_recognizer")
        if component is not None and component.kind in kinds and event.state in ("installed", "not_installed"):
            self._restart_input_soon(f"{component.kind} {event.state}")

    def _data_recognizer(self) -> Any:
        get = self.settings.get
        dirs = self.models("data_recognizer", None)
        if not dirs:
            log.warning("no data recogniser installed: commands with data give recognition_failed")
            return None
        gpu = self.system.gpu()
        runtime = self.models("gpu_runtime", None)
        probe = GpuProbe(self.process_runner, self.components)
        decision = probe.decide(
            versions=ProbeVersions(_version("ctranslate2"), "12.9.2.10" if runtime else None,
                                   gpu.driver if gpu else None, gpu.name if gpu else None, gpu.arch if gpu else None),
            gpu_runtime_id=None, model_dir=dirs[0],
        )  # fmt: skip
        device = decision.device if runtime else "cpu"
        settings = dict((get("input.engine_settings", {}) or {}).get("data_recognizer", {}) or {})
        try:
            return whisper.create(settings, dirs[0], device, runtime[0] if runtime and device == "cuda" else None)
        except Exception as exc:  # noqa: BLE001 - listening works without data recognition
            log.warning("data recogniser not loaded (%s)", type(exc).__name__)
            return None

    # --- commands from the tray and hotkeys ---------------------------------------------------------

    def _on_platform_command(self, event: PlatformCommand) -> None:
        if event.action == "stop":
            self.bus.publish(RequestCancel("key"))
        elif event.action == "pause_listening" and self.voice is not None:
            self.voice.set_paused(not self.voice.paused)
        elif event.action == "open_main":
            self.open_page("/")
        elif event.action == "open_settings":
            self.open_page("/settings")
        elif event.action == "exit":
            threading.Thread(target=self._exit, name="exit", daemon=True).start()

    def _on_settings(self, event: SettingsChanged) -> None:
        """Apply a changed setting where it acts: a page's change or a hand edit alike (D6)."""
        keys = set(event.keys)
        get = self.settings.get
        if "ui.language" in keys:
            self._retitle_builtins()
            if self.tray is not None:
                self.tray.refresh()
        if "languages.command" in keys:
            threading.Thread(target=self._change_command_language, name="command-language", daemon=True).start()
        if "languages.output" in keys:
            self._assign_voices()
        if "audio.input_device" in keys and self.voice is not None:
            self.voice.reopen()
        if "audio.output_device" in keys and hasattr(self.player, "reopen"):
            self.player.reopen()
        if keys & {"audio.echo_canceller", "audio.output_device"} or any(k.startswith("audio.echo_devices") for k in keys):
            self._apply_echo()
        if "llm.model" in keys and self.llm is not None:
            self.llm.set_model(str(get("llm.model", "")))
            if get("llm.model"):
                threading.Thread(target=self.llm.ensure_ready, name="llm-ready", daemon=True).start()  # LLM-5
        if any(k == "llm.provider" or k.startswith("llm.settings") for k in keys):
            self._recreate_llm_provider()
        if keys & {"history.enabled", "history.save_to_disk", "history.max_entries"}:
            self.history.set_storage(bool(get("history.enabled", True)), bool(get("history.save_to_disk", True)),
                                     int(get("history.max_entries", 1000)))  # fmt: skip
        if self.hotkeys is not None:
            for action in ("stop", "pause_listening"):
                wanted = str(get(f"hotkeys.{action}", ""))
                if f"hotkeys.{action}" in keys and self.hotkeys.binding(action) != wanted:
                    reason = self.hotkeys.bind(action, wanted)  # a hand edit: same rule as the page (FRS-15)
                    if reason is not None:
                        log.warning("hotkey for %s not active (%s)", action, reason)

    def _exit(self) -> None:
        """Tray "Exit": confirmed natively while background tasks run (CMD-26), then everything stops."""
        tasks = self.dispatcher.tasks() if getattr(self, "dispatcher", None) is not None else []
        if tasks and self.tray is not None:
            names = ", ".join(t.title for t in tasks)
            if not self.tray.confirm(self.locales.text("tray.exit_confirm", self.ui_language(), tasks=names)):
                return
        self.stop()

    # --- shutdown -----------------------------------------------------------------------------------

    def stop(self) -> None:
        """Exit: everything stops, background tasks too (CMD-26)."""
        with self._input_lock:
            self._stopping = True
            if self._input_timer is not None:
                self._input_timer.cancel()
        if getattr(self, "bus", None) is not None:
            self.bus.publish(RequestCancel("exit"))
            self.bus.flush(2.0)
        for close in reversed(self._closers):
            try:
                close()
            except Exception:  # noqa: BLE001 - every closer runs
                log.exception("shutdown step failed")
        self._closers.clear()
        self.exited.set()


def _disable_onnx_telemetry() -> None:
    """ONNX Runtime's official Windows builds log events to Windows' diagnostics by default; the app
    turns that off for the process (the copy inside sherpa-onnx offers no switch from Python)."""
    try:
        import onnxruntime

        onnxruntime.disable_telemetry_events()
    except Exception:  # noqa: BLE001 - a missing or older runtime never stops the app
        log.warning("ONNX Runtime telemetry could not be switched off")


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def describe(app: App) -> Mapping[str, Any]:
    """A short status for the console."""
    return {"listening": app.voice is not None, "llm": app.llm is not None, "python": sys.version.split()[0]}
