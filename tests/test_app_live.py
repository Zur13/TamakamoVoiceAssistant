# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole app end to end on a recorded session, with real models (stage 2 exit: "echo works").

Wake phrase (the user's recorded sample) -> "echo" and a sentence spoken by a Piper voice -> the real
pipeline, Vosk, Whisper, commands, history, Piper and the speech sink. The player records instead of
playing, and Whisper transcribes what the app said, so the check needs no ears.

Needs ``TAMAKAMO_TEST_MODELS`` and ``TAMAKAMO_TEST_AUDIO`` (see ``tests/engines/audio.py``) plus
``TAMAKAMO_TEST_DEV_MODELS``: the folder ``tools/dev_models.py`` filled (``catalog.json``, ``models``).
"""

import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from engines.audio import need_audio, need_model
from tamakamo.app.wiring import App, AppOptions
from tamakamo.contracts.common import DeviceStatus
from tamakamo.core.files import dump_yaml
from tamakamo.core.paths import AppPaths
from tamakamo.input.sources import FileSource, read_wav

ROOT = Path(__file__).resolve().parents[1]


class NoOtherAudio:
    """Never touches the user's real audio sessions during tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def lower(self, mode, duck_level, app_device) -> None:  # type: ignore[no-untyped-def]
        self.calls.append(f"lower:{mode}")

    def restore(self) -> None:
        self.calls.append("restore")

    def recover(self) -> None:
        self.calls.append("recover")

    def last_error(self) -> None:
        return None
RATE = 16000


def dev_root() -> Path:
    value = os.environ.get("TAMAKAMO_TEST_DEV_MODELS")
    if not value or not (Path(value) / "catalog.json").is_file():
        pytest.skip("set TAMAKAMO_TEST_DEV_MODELS to the folder tools/dev_models.py filled")
    return Path(value)


class RecordingPlayer:
    """Plays nothing; keeps what the app would have played (resampled to 16 kHz)."""

    def __init__(self) -> None:
        self.sounds: list[np.ndarray] = []
        self._stop = threading.Event()

    def play(self, samples: np.ndarray, rate: int, on_start) -> bool:  # type: ignore[no-untyped-def]
        self._stop.clear()
        on_start()
        positions = np.arange(0, samples.size, rate / RATE)
        self.sounds.append(np.interp(positions, np.arange(samples.size), samples).astype(np.float32))
        return not self._stop.wait(min(samples.size / rate, 0.3))

    def stop(self) -> None:
        self._stop.set()

    def device(self) -> DeviceStatus:
        return DeviceStatus("recording", True)

    def subscribe(self, listener) -> None:  # type: ignore[no-untyped-def]
        pass


def speak(app_voice, text: str) -> np.ndarray:  # type: ignore[no-untyped-def]
    chunks = list(app_voice.synthesize(text, app_voice_id(app_voice)))
    samples = np.concatenate([c.samples for c in chunks])
    rate = chunks[0].sample_rate
    return np.interp(np.arange(0, samples.size, rate / RATE), np.arange(samples.size), samples).astype(np.float32)


def app_voice_id(synth) -> str:  # type: ignore[no-untyped-def]
    return synth.voices()[0].voice_id


LANGUAGES = {
    "ru": ("piper-ru_ru-denis-medium", "vosk-small-ru", "эхо", "сегодня хорошая погода", ("хорош", "погод"), ("хорош", "погод")),
    "en": ("piper-en_us-joe-medium", None, "echo", "the weather is nice today", ("weather", "nice"), ("weather", "nice")),
    # needs TAMAKAMO_TEST_LLM_MODEL: the question goes to LM Studio and the answer is spoken
    "en-question": ("piper-en_us-joe-medium", None, "question", "what is the capital of italy", ("capital", "italy"), ("rome",)),
}
LLM_MODEL = os.environ.get("TAMAKAMO_TEST_LLM_MODEL", "")


@pytest.mark.parametrize("case", sorted(LANGUAGES))
def test_voice_request_end_to_end(case: str, tmp_path: Path) -> None:
    voice, vosk_folder, command, data_text, expected, answer_words = LANGUAGES[case]
    language = case.split("-")[0]
    command_id = {"эхо": "echo"}.get(command, command)  # the spoken phrase -> the command id
    if command == "question" and not LLM_MODEL:
        pytest.skip("set TAMAKAMO_TEST_LLM_MODEL for the LLM question")
    root = dev_root()
    proto = need_model("vad").parent
    testdata = need_audio()
    paths = AppPaths(ROOT, tmp_path / "settings", tmp_path / "local")
    paths.wake_samples_dir.mkdir(parents=True)
    for sample in sorted((testdata / "templates" / "pavel-s3").glob("*.wav")):
        shutil.copy(sample, paths.wake_samples_dir / sample.name)
    paths.settings_dir.mkdir(parents=True, exist_ok=True)
    paths.settings_file.write_text(dump_yaml({
        "version": 1,
        "languages": {"command": language, "data": [language], "output": [language]},
        "output": {"voices": {language: voice}},
        "audio": {"echo_canceller": "speex"},
        "history": {"enabled": True, "save_to_disk": True, "max_entries": 100},
        "llm": {"model": LLM_MODEL, "settings": {"context_length": 8192}},
    }), encoding="utf-8")  # fmt: skip
    models = root / "models"
    by_kind: dict[str, list[Path]] = {
        "vad": [proto / "vad"],
        "wake_embedding": [proto / "embedding"],
        "wake_kws": [proto / "kws-gigaspeech", proto / "kws-zh-en"],
        "data_recognizer": [models / "faster-whisper-small"],
    }
    command_dir = (proto / vosk_folder / "vosk-model-small-ru-0.22") if vosk_folder else models / "vosk-small-en-us-0.15"

    def locate(kind: str, lang: str | None) -> list[Path]:
        if kind == "command_recognizer":
            return [command_dir] if lang == language else []
        return [p for p in by_kind.get(kind, []) if p.exists()]

    player = RecordingPlayer()
    app = App(AppOptions(paths, catalog_file=root / "catalog.json", models_dir=models, models=locate,
                         audio_source=None, player=player, other_audio=NoOtherAudio(), hotkeys=False, watch_devices=False))  # fmt: skip

    # The session: the recorded wake phrase, the command and the data in the Piper voice.
    from tamakamo.components.catalog import load_catalog
    from tamakamo.components.manager import ComponentManager
    from tamakamo.output.providers.piper import PiperSynthesizer

    synth = PiperSynthesizer(ComponentManager(load_catalog(root / "catalog.json"), models), [voice])
    wake = read_wav(sorted(paths.wake_samples_dir.glob("*.wav"))[0])
    session = np.concatenate([
        np.zeros(RATE, np.float32), wake, np.zeros(int(0.15 * RATE), np.float32), speak(synth, command),
        np.zeros(int(0.5 * RATE), np.float32), speak(synth, data_text), np.zeros(4 * RATE, np.float32),
    ])  # fmt: skip
    source = FileSource(samples=session, realtime=True, tail_s=2.0)
    app.options.audio_source = source
    app.start()
    try:
        assert app.voice is not None, "listening did not start"
        deadline = time.monotonic() + 180
        finished: list = []  # type: ignore[type-arg]
        while time.monotonic() < deadline:
            app.bus.flush(1.0)
            finished = _events(app, "request.finished")
            if finished:
                break
            time.sleep(0.2)
        assert finished, "no request finished"
        time.sleep(1.0)
    finally:
        app.stop()
    log = [json.loads(line) for line in (paths.logs_dir / "tamakamo.jsonl").read_text(encoding="utf-8").splitlines()]
    received = [r for r in log if r["kind"] == "request.received" and r.get("command_id")]
    assert received and received[0]["command_id"] == command_id, received
    assert received[0]["data"]["text"] is None and received[0]["data"]["text_len"] > 5  # the log holds no text (SEC-3)
    history = [json.loads(line) for line in paths.history_file.read_text(encoding="utf-8").splitlines()]
    heard = history[-1]["data"]["text"].lower()
    assert all(word in heard for word in expected), heard
    assert history[-1]["status"] == "done" and history[-1]["command_id"] == command_id
    # What the app said, transcribed back.
    spoken = np.concatenate([s for s in player.sounds if s.size > 0.5 * RATE])
    from faster_whisper import WhisperModel

    model = WhisperModel(str(models / "faster-whisper-small"), device="cpu", compute_type="int8", local_files_only=True)
    segments, _ = model.transcribe(spoken, language=language, beam_size=1)
    said = "".join(s.text for s in segments).lower()
    print(f"\nheard: {heard!r}; the app said: {said!r}")
    assert all(word in said for word in answer_words), said


def _events(app: App, topic: str) -> list:  # type: ignore[type-arg]
    log = app.paths.logs_dir / "tamakamo.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if f'"kind":"{topic}"' in line]
