# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's entry point: tray icon, local pages and the voice loop, plus a developer console.

    uv run python -m tamakamo [--catalog FILE] [--models-dir DIR] [--prototype-models DIR] [--no-ui]

One instance per user session (RUN-5): a second start asks the running one to open its main screen and
exits. The tray icon opens the main screen and the settings (RUN-12); while listening is not configured,
the main screen opens at start and shows what is missing (FRS-12).

When started from a console, it also prints the application state, recognised commands and what the app
says, and typed lines are text requests (ARC-9): ``<command id> [data]``, for example ``echo hello``;
``!stop`` is the Stop button, ``!pause`` toggles the listening pause, ``!quit`` exits. ``--no-ui`` runs
the console alone, without tray and pages. ``--prototype-models`` is a development aid: VAD, wake and
command models from a folder laid out like the prototype's ``models``, for components the development
catalog does not list. The console is a developer tool, so its few labels are not localised.
"""

import argparse
import sys
import threading
from pathlib import Path

from tamakamo.app.wiring import App, AppOptions, ModelLocator, catalog_locator
from tamakamo.contracts.events import RequestCancel, RequestReceived, ResultSay
from tamakamo.core.paths import AppPaths
from tamakamo.platform.instance import SingleInstance, ask_running_instance_to_open_main

PROTOTYPE_LAYOUT = {
    "vad": ["vad"],
    "wake_embedding": ["embedding"],
    "wake_kws": ["kws-gigaspeech", "kws-zh-en"],
}


def prototype_locator(root: Path, fallback: ModelLocator) -> ModelLocator:
    def locate(kind: str, language: str | None) -> list[Path]:
        found = fallback(kind, language)
        if found:
            return found
        if kind == "command_recognizer" and language == "ru":
            path = root / "vosk-small-ru" / "vosk-model-small-ru-0.22"
            return [path] if path.is_dir() else []
        return [root / name for name in PROTOTYPE_LAYOUT.get(kind, []) if (root / name).is_dir()]

    return locate


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="tamakamo", description="Tamakamo voice assistant")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--prototype-models", type=Path)
    parser.add_argument("--no-ui", action="store_true", help="console only: no tray icon and no pages")
    args = parser.parse_args(argv)

    instance = SingleInstance()
    if not instance.first:
        opened = ask_running_instance_to_open_main()
        _out("Tamakamo is already running; " + ("its main screen opens." if opened else "it is still starting."))
        instance.close()
        return 0
    try:
        return _run(args, argv)
    finally:
        instance.close()


def _run(args: argparse.Namespace, argv: list[str]) -> int:
    paths = AppPaths.from_environment()
    ui = not args.no_ui
    options = AppOptions(paths, catalog_file=args.catalog, models_dir=args.models_dir, ui=ui, tray=ui,
                         autostart_command=autostart_command(argv) if ui else None)  # fmt: skip
    app = App(options)
    if args.prototype_models is not None:
        app.options.models = _late_locator(app, args.prototype_models)
    app.start()
    for error in app.file_errors():
        _out(f"file error: {error}")
    _out(f"listening: {app.voice is not None}; LLM: {app.llm is not None}; type '!quit' to exit")
    if app.ui is not None:
        _out("main screen and settings: click the tray icon or use its menu")
        if not app.wizard.done or app.no_models_installed():
            app.open_page("/wizard")  # FRS-1: the setup wizard opens on the first start
        elif app.voice is None:
            app.open_page("/")  # FRS-12: show what is missing
    app.bus.subscribe("console", {
        "app.state": lambda e: _out(f"[{e.state}]"),
        "request.received": _on_request,
        "result.say": _on_say,
    })  # fmt: skip
    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=_read_console, args=(app,), name="console", daemon=True).start()
    try:
        while not app.exited.wait(0.5):
            pass
    except KeyboardInterrupt:
        app.stop()
    return 0


def _read_console(app: App) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "!quit":
            break
        if line == "!stop":
            app.bus.publish(RequestCancel("ui"))
        elif line == "!pause" and app.voice is not None:
            app.voice.set_paused(not app.voice.paused)
        elif app.text is not None:
            command, _, data = line.partition(" ")
            language = (app.settings.get("languages.data", ["en"]) or ["en"])[0]
            app.text.submit(command, data or None, language)
    threading.Thread(target=app.stop, name="exit", daemon=True).start()


def autostart_command(argv: list[str]) -> str:
    """The ``Run`` value for this way of starting (INS-9): the windowless interpreter next to this one
    with the same arguments. The installer's launcher replaces it at stage 6."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    parts = [str(windowless if windowless.is_file() else exe), "-m", "tamakamo", *argv]
    return " ".join(f'"{part}"' if (" " in part or not part) else part for part in parts)


def _out(text: str) -> None:
    if sys.stdout is not None:  # None under pythonw
        print(text, flush=True)


def _late_locator(app: App, root: Path) -> ModelLocator:
    """Resolve the catalog locator lazily: the component store exists only after ``start`` begins."""

    def locate(kind: str, language: str | None) -> list[Path]:
        return prototype_locator(root, catalog_locator(app.catalog, app.components))(kind, language)

    return locate


def _on_request(event: RequestReceived) -> None:
    if event.aborted:
        _out(f"  intake aborted: {event.aborted}")
    elif event.command_id is None:
        _out("  no command")
    else:
        data = f" | {event.data.text}" if event.data and event.data.text else ""
        _out(f"> {event.command_id}{data}")


def _on_say(event: ResultSay) -> None:
    if event.standard:
        _out(f"  ({event.standard})")
    elif event.text:
        _out(f"< {event.text.strip()}")


if __name__ == "__main__":
    sys.exit(main())
