# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The real input path on recorded sessions: file source -> EchoStage -> phrase_command_data with Silero,
DTW, KWS and Vosk (V4 with real engines). Runs only with ``TAMAKAMO_TEST_MODELS`` and
``TAMAKAMO_TEST_AUDIO`` set (see ``tests/engines/audio.py``); the data recogniser is a test double that
records what it was given, because no Whisper model is installed for tests."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from engines.audio import need_audio, need_model
from tamakamo.contracts.input import SAMPLE_RATE, PhraseEntry, Request, Transcript
from tamakamo.core.clock import SessionClock
from tamakamo.input.echo import EchoStage
from tamakamo.input.pipeline import Engines, PhraseCommandDataPipeline
from tamakamo.input.providers import dtw, sherpa_kws, silero, vosk
from tamakamo.input.service import InputContext
from tamakamo.input.sources import FileSource, read_wav

ENTRIES = (
    PhraseEntry("translate_from_italian", ("перевод итальянского", "переведи итальянский"), "it", "required"),
    PhraseEntry("translate_to_italian", ("перевод на итальянский",), "ru", "required"),
    PhraseEntry("conjugate_verb", ("спряжения глагола", "формы глагола"), "it", "required"),
)


class Recorder:
    languages = frozenset({"it", "ru"})

    def __init__(self) -> None:
        self.durations: list[float] = []

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript:
        self.durations.append(audio.size / SAMPLE_RATE)
        return Transcript("data", language)


class Book:
    version = 1

    def entries(self, language: str) -> list[PhraseEntry]:
        return list(ENTRIES)


@pytest.fixture(scope="module")
def engines() -> Engines:
    models = need_model("vad")
    root = models.parent
    trap = ["и", "в", "не", "на", "я", "что", "это", "как", "так", "вот", "да", "нет", "ну"]
    recognizer = vosk.create({}, root / "vosk-small-ru" / "vosk-model-small-ru-0.22")
    recognizer.set_phrases([p for e in ENTRIES for p in e.phrases], trap)
    return Engines(
        vad=silero.create({}, root / "vad"),
        pause_vad=silero.create({}, root / "vad"),
        detectors=[
            dtw.create({}, root / "embedding", need_audio() / "templates" / "pavel-s3"),
            sherpa_kws.create({}, root / "kws-gigaspeech", root / "kws-zh-en"),
        ],
        recognizer=recognizer,
        data=Recorder(),
    )


def sessions(kind: str) -> list[dict]:
    rows = [json.loads(line) for line in (need_audio() / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["kind"] == kind and r["noise"] == "clean"]


def run_session(engines: Engines, path: Path, bus) -> Request | None:  # type: ignore[no-untyped-def]
    engines.vad.reset()
    for detector in engines.detectors:
        detector.reset()
    done = threading.Event()
    got: list[Request] = []
    source = FileSource(samples=read_wav(path), tail_s=7.0)
    pipeline = PhraseCommandDataPipeline({}, engines)
    ctx = InputContext(
        phrases=Book(), components=None, providers=None, events=bus, llm=None, language=lambda: "ru",
        trap_words_source=lambda: ["и", "в", "не", "на", "я", "что", "это", "как", "так", "вот", "да", "нет", "ну"],
        mic_state=lambda: "ok", engines=lambda: engines,
    )  # fmt: skip
    pipeline.start(EchoStage(source, SessionClock()), ctx, lambda r: (got.append(r), done.set()))
    done.wait(60) or source.finished.wait(60)
    pipeline.stop("exit")
    return got[0] if got else None


def test_commands_and_data_from_recorded_sessions(engines: Engines, recording_bus) -> None:  # type: ignore[no-untyped-def]
    rows = sessions("positive")
    audio = need_audio()
    correct, data_ok, missed = 0, 0, []
    for row in rows:
        before = len(engines.data.durations)  # type: ignore[union-attr]
        request = run_session(engines, audio / row["file"], recording_bus.bus)
        if request is not None and request.command_id == row["command"]:
            correct += 1
            if request.data is not None and len(engines.data.durations) > before:  # type: ignore[union-attr]
                duration = engines.data.durations[-1]  # type: ignore[union-attr]
                if duration >= row["data_end"] - row["command_end"] - 0.3:
                    data_ok += 1
        else:
            missed.append((row["file"], request.command_id if request else "no wake"))
    print(f"\ncommands {correct}/{len(rows)}, whole data {data_ok}/{correct}, missed {missed}")
    assert correct >= 0.9 * len(rows), missed
    assert data_ok >= 0.9 * correct


def test_wake_phrase_without_a_command_runs_nothing(engines: Engines, recording_bus) -> None:  # type: ignore[no-untyped-def]
    rows = sessions("nocommand")
    false = [row["file"] for row in rows
             if (r := run_session(engines, need_audio() / row["file"], recording_bus.bus)) is not None and r.command_id]  # fmt: skip
    print(f"\nfalse commands {len(false)}/{len(rows)}: {false}")
    assert len(false) <= 0.1 * len(rows)
