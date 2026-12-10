# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Console runner for stage 2 (no UI yet): the real voice loop on the microphone and the speakers.

    uv run python -m tamakamo [--catalog FILE] [--models-dir DIR] [--prototype-models DIR]

It prints the application state, recognised commands and what the app says. Typed lines are text
requests (ARC-9): ``<command id> [data]``, for example ``echo hello`` or ``question what is a fjord``;
``!stop`` is the Stop button, ``!pause`` toggles the listening pause, ``!quit`` exits.

``--prototype-models`` is a development aid: VAD, wake and command models from a folder laid out like
the prototype's ``models``, for components the development catalog does not list. This console is a
developer tool, not the app's interface, so its few labels are not localised.
"""

import argparse
import sys
from pathlib import Path

from tamakamo.app.wiring import App, AppOptions, ModelLocator, catalog_locator
from tamakamo.contracts.events import RequestCancel, RequestReceived, ResultSay
from tamakamo.core.paths import AppPaths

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
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(prog="tamakamo", description="Tamakamo voice loop in the console")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--prototype-models", type=Path)
    args = parser.parse_args(argv)

    paths = AppPaths.from_environment()
    app = App(AppOptions(paths, catalog_file=args.catalog, models_dir=args.models_dir))
    if args.prototype_models is not None:
        app.options.models = _late_locator(app, args.prototype_models)
    app.start()
    print(f"listening: {app.voice is not None}; LLM: {app.llm is not None}; type '!quit' to exit")
    app.bus.subscribe("console", {
        "app.state": lambda e: print(f"[{e.state}]"),
        "request.received": _on_request,
        "result.say": _on_say,
    })  # fmt: skip
    try:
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
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
    return 0


def _late_locator(app: App, root: Path) -> ModelLocator:
    """Resolve the catalog locator lazily: the component store exists only after ``start`` begins."""

    def locate(kind: str, language: str | None) -> list[Path]:
        return prototype_locator(root, catalog_locator(app.catalog, app.components))(kind, language)

    return locate


def _on_request(event: RequestReceived) -> None:
    if event.aborted:
        print(f"  intake aborted: {event.aborted}")
    elif event.command_id is None:
        print("  no command")
    else:
        data = f" | {event.data.text}" if event.data and event.data.text else ""
        print(f"> {event.command_id}{data}")


def _on_say(event: ResultSay) -> None:
    if event.standard:
        print(f"  ({event.standard})")
    elif event.text:
        print(f"< {event.text.strip()}")


if __name__ == "__main__":
    sys.exit(main())
