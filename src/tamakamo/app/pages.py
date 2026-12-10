# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the System check, diagnostic package and About pages show, assembled from the modules
(FRS-2, NFR-6, REL-5). ``app`` owns this because it alone sees every module.

The diagnostic package holds versions, component states, the system check and the log: never audio,
history or request text (the log carries request text only while SEC-3 debug logging is on).
"""

import datetime as dt
import importlib.metadata
import io
import json
import logging
import platform
import re
import sys
import zipfile
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tamakamo.app.wiring import App

log = logging.getLogger(__name__)

SOURCE_URL = "https://github.com/Zur13/TamakamoVoiceAssistant"
BLUETOOTH_HINTS = re.compile(r"hands-free|bluetooth|\bbt\b|headset", re.IGNORECASE)
LIBRARIES = (
    "comtypes", "ctranslate2", "faster-whisper", "numpy", "onnxruntime", "piper-tts", "pycaw", "pyyaml",
    "sherpa-onnx", "sounddevice", "vosk", "winrt-runtime", "psutil",
)  # fmt: skip
MODEL_CARD_NAMES = ("MODEL_CARD", "MODEL_CARD.md", "MODEL_CARD.txt")


def _item(item_id: str, status: str, advice: str | None = None, **values: Any) -> dict[str, Any]:
    return {"id": item_id, "status": status, "advice": advice, "values": values}


def system_check(app: "App") -> dict[str, Any]:
    """FRS-2: the platform's checks plus LM Studio, microphone, capture mode and echo canceller."""
    items: list[dict[str, Any]] = []
    try:
        items = [asdict(i) | {"values": dict(i.values)} for i in app.system.check()]
    except Exception:  # noqa: BLE001 - a failing probe shows as one failed item
        log.exception("system check failed")
        items = [_item("system", "failed", "system.advice.check_failed")]
    llm = getattr(app, "llm", None)
    if llm is None:
        items.append(_item("llm", "warning", "system.advice.llm_not_set"))
    else:
        try:
            status = llm.status()
            state = status.state
        except Exception:  # noqa: BLE001
            state, status = "not_running", None
        if state == "available":
            items.append(_item("llm", "ok", None, model=(status.model_loaded if status else None) or "—"))
        else:
            items.append(_item("llm", "warning", f"system.advice.llm_{state}"))
    voice = app.voice
    if voice is None:
        items.append(_item("microphone", "warning", "system.advice.not_listening"))
    else:
        mic = voice.mic
        device = voice.device().name
        if mic == "ok":
            items.append(_item("microphone", "ok", None, device=device))
        elif mic == "busy":
            items.append(_item("microphone", "warning", "system.advice.mic_busy", device=device))
        elif mic == "no_signal":
            items.append(_item("microphone", "warning", "system.advice.mic_no_signal", device=device))
        else:
            items.append(_item("microphone", "failed", "system.advice.mic_lost"))
        items.append(_item("capture_mode", "ok", None, mode="shared"))
        echo = voice.echo_status()
        if echo.active:
            items.append(_item("echo_canceller", "ok", None, delay_ms=echo.delay_ms))
        else:
            items.append(_item("echo_canceller", "warning", "system.advice.echo_failed" if echo.failed else "system.advice.echo_off"))
        if BLUETOOTH_HINTS.search(device or ""):
            items.append(_item("bluetooth", "warning", "system.advice.bluetooth", device=device))
    gpu = None
    try:
        info = app.system.gpu()
        gpu = asdict(info) if info is not None else None
    except Exception:  # noqa: BLE001
        log.info("gpu information unavailable")
    return {"items": items, "gpu": gpu}


def versions(app: "App") -> dict[str, Any]:
    libraries = {}
    for name in ("tamakamo", *LIBRARIES):
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": sys.version.split()[0], "windows": platform.version(), "machine": platform.machine(),
            "packages": libraries}  # fmt: skip


def diagnostics(app: "App") -> tuple[str, bytes]:
    """NFR-6: versions, component states, the system check and the log files, nothing else."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("versions.json", json.dumps(versions(app), indent=2))
        archive.writestr("components.json", json.dumps(dict(app.components.states()), indent=2))
        archive.writestr("system.json", json.dumps(system_check(app), indent=2, default=str))
        logs_dir = app.paths.logs_dir
        for path in sorted(logs_dir.glob("tamakamo*.jsonl")) if logs_dir.is_dir() else []:
            archive.write(path, f"log/{path.name}")
    log.info("diagnostic package exported")
    return f"tamakamo-diagnostics-{stamp}.zip", buffer.getvalue()


def _library(name: str) -> dict[str, Any] | None:
    try:
        meta = importlib.metadata.metadata(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    licence = meta.get("License-Expression") or ""
    if not licence or len(licence) > 80:
        classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        licence = ", ".join(classifiers) or (meta.get("License") or "")[:80]
    urls = [u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []]
    home = meta.get("Home-page") or next((u for u in urls if u.startswith("https://")), None)
    return {"name": meta.get("Name") or name, "version": meta.get("Version"), "licence": licence, "url": home}


def about(app: "App") -> dict[str, Any]:
    """REL-5: the app's licence, its libraries, speexdsp's text, the installed models with their
    licences and each installed voice's MODEL_CARD."""
    try:
        version = importlib.metadata.version("tamakamo")
    except importlib.metadata.PackageNotFoundError:
        version = "dev"
    libraries = [lib for lib in (_library(n) for n in LIBRARIES) if lib is not None]
    speexdsp = app.paths.program_dir / "third_party" / "speexdsp" / "COPYING"
    models = []
    for component in getattr(app.catalog, "components", ()):
        path = app.components.path(component.id)
        if path is None:
            continue
        card = None
        if component.kind == "voice":
            for name in MODEL_CARD_NAMES:
                found = next(iter(sorted(path.rglob(name))), None)
                if found is not None:
                    card = found.read_text(encoding="utf-8", errors="replace")[:20000]
                    break
        models.append({"id": component.id, "kind": component.kind, "licence": component.license.spdx or component.license.cls,
                       "licence_class": component.license.cls, "source": component.license.source, "model_card": card})  # fmt: skip
    return {
        "app": {"name": "Tamakamo", "version": version, "licence": "GPL-3.0-or-later", "source": SOURCE_URL},
        "python": sys.version.split()[0],
        "libraries": libraries,
        "speexdsp": speexdsp.read_text(encoding="utf-8", errors="replace") if speexdsp.is_file() else None,
        "models": models,
    }


def user_sounds(app: "App") -> list[str]:
    """The user's cue sounds (RSP-3): WAV files in ``sounds`` of the settings folder."""
    folder = app.paths.user_sounds_dir
    return sorted(p.name for p in folder.glob("*.wav")) if folder.is_dir() else []


def save_user_sound(app: "App", name: str, data: bytes) -> str:
    """Check a WAV the page uploaded and keep it as a cue sound; ``ValueError`` if unusable."""
    from tamakamo.output.cues import USER_NAME, read_user_sound

    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", name.rsplit(".", 1)[0]).strip("-")[:36] or "sound"
    file_name = f"{stem}.wav"
    if not USER_NAME.match(file_name) or len(data) > MAX_SOUND_BYTES:
        raise ValueError("too_large" if len(data) > MAX_SOUND_BYTES else "bad_name")
    folder = app.paths.user_sounds_dir
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{file_name}.tmp"
    tmp.write_bytes(data)
    try:
        read_user_sound(tmp)  # raises ValueError for anything that is not a usable WAV
    except ValueError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(folder / file_name)
    log.info("user cue sound saved")
    return file_name


MAX_SOUND_BYTES = 1_000_000
