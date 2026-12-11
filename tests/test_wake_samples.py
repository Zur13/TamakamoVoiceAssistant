# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wake phrase samples and the control check (FRS-7, SEC-2, SEC-7).

The pipeline records a take from the raw microphone while idle and counts triggers without opening an
intake; ``judge`` trims a take by loudness and refuses unsuitable ones; ``SampleStore`` keeps WAV files.
"""

import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from tamakamo.contracts.input import SAMPLE_RATE, Detection
from tamakamo.core.clock import SessionClock
from tamakamo.input.echo import EchoStage
from tamakamo.input.pipeline import Engines, PhraseCommandDataPipeline
from tamakamo.input.samples import MARGIN_S, SampleStore, judge, judge_level, trim
from tamakamo.input.service import InputContext, VoiceInput
from tamakamo.input.sources import FileSource
from test_pipeline import ECHO, FakeData, LevelVad, Phrases, ScriptedRecognizer, at, audio

S = SAMPLE_RATE


def speech(seconds: float, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * S)) / S
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def take(before: float, voiced: float, after: float, amplitude: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(3)
    noise = lambda s: 0.001 * rng.standard_normal(int(s * S)).astype(np.float32)  # noqa: E731
    return np.concatenate([noise(before), speech(voiced, amplitude) + noise(voiced), noise(after)])


# --- judging a take ------------------------------------------------------------------------------


def test_a_take_is_cut_to_its_speech_with_margins() -> None:
    sample, voiced = trim(take(1.0, 1.0, 1.2))
    assert abs(voiced - 1.0) < 0.06
    assert abs(sample.size / S - (1.0 + 2 * MARGIN_S)) < 0.08


@pytest.mark.parametrize(
    ("audio_in", "reason"),
    [
        (take(0.5, 1.0, 0.8), None),
        (take(0.5, 0.2, 0.8), "too_short"),
        (take(0.5, 3.5, 0.8), "too_long"),
        (take(0.5, 1.0, 0.8, amplitude=0.006), "too_quiet"),
        (take(0.5, 1.0, 0.8, amplitude=1.2), "too_loud"),
        (np.zeros(S, np.float32), "no_speech"),
    ],
)
def test_unsuitable_takes_are_refused(audio_in: np.ndarray, reason: str | None) -> None:
    assert judge(np.clip(audio_in, -1.0, 1.0))[3] == reason


def test_the_store_keeps_wav_files_and_deletes_them(tmp_path: Path) -> None:
    store = SampleStore(tmp_path / "wake_samples")
    assert store.list() == []
    first = store.save(speech(1.0))
    second = store.save(speech(0.8))
    assert first.id != second.id and [s.id for s in store.list()] == [first.id, second.id]
    with wave.open(str(tmp_path / "wake_samples" / f"{first.id}.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
    assert store.read(first.id) is not None and abs(store.read(first.id).size - S) <= 1  # type: ignore[union-attr]
    assert not store.delete("../../etc") and not store.delete("missing")
    assert store.delete(first.id) and [s.id for s in store.list()] == [second.id]
    assert store.delete_all() == 1 and store.list() == []


# --- the pipeline's jobs ----------------------------------------------------------------------------


@dataclass
class TimedDetector:
    """Fires at given positions; counts resets and reloads."""

    triggers: list[int]
    name: str = "dtw"
    resets: int = 0
    reloads: int = 0
    fired: list[int] = field(default_factory=list)

    def feed(self, frame: np.ndarray, position: int) -> Detection | None:
        for trigger in self.triggers:
            if trigger not in self.fired and position <= trigger < position + frame.size:
                self.fired.append(trigger)
                return Detection(self.name, trigger, 0.05, phrase_end=trigger)
        return None

    def reset(self) -> None:
        self.resets += 1

    def reload_samples(self) -> int:
        self.reloads += 1
        return 1


class Rig:
    def __init__(self, bus, samples: np.ndarray, detector: TimedDetector, folder: Path) -> None:  # type: ignore[no-untyped-def]
        self.detector = detector
        self.engines = Engines(LevelVad(), LevelVad(), [detector], ScriptedRecognizer(None, 0, 0), FakeData())
        self.source = FileSource(samples=samples, realtime=True, tail_s=2.0)
        self.echo = EchoStage(self.source, SessionClock())
        self.pipeline = PhraseCommandDataPipeline({}, self.engines)
        self.ctx = InputContext(
            phrases=Phrases(ECHO), components=None, providers=None, events=bus, llm=None, language=lambda: "en",
            trap_words_source=lambda: [], mic_state=lambda: "ok", engines=lambda: self.engines,
        )  # fmt: skip
        self.voice = VoiceInput(bus, self.source, self.echo, self.pipeline, self.ctx, samples=SampleStore(folder))
        self.requests: list[object] = []
        self.voice._emit = self.requests.append  # type: ignore[method-assign]

    def __enter__(self) -> "Rig":
        self.voice.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.voice.close()


def test_record_saves_a_sample_from_the_raw_microphone(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    samples = audio(4.0, [(1.0, 1.9)])
    detector = TimedDetector([at(1.6)])  # would fire inside the take
    with Rig(recording_bus.bus, samples, detector, tmp_path / "samples") as rig:
        result = rig.voice.record_sample(timeout_s=10)
        assert result.reason is None and result.sample is not None
        assert 0.8 < result.speech_s < 1.0 and result.level_db is not None and result.level_db > -30
        assert [s.id for s in rig.voice.samples()] == [result.sample.id]
        assert detector.reloads == 1 and detector.resets >= 1  # loaded at once; the phrase cannot trigger later
        assert rig.requests == []  # no intake while recording
        assert [e.state for e in recording_bus.of("input.state")] == ["idle"]
        assert rig.voice.delete_samples() == 1 and rig.voice.samples() == [] and detector.reloads == 2


def test_record_without_speech_is_refused(recording_bus, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import tamakamo.input.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "SAMPLE_WAIT_S", 1.0)
    with Rig(recording_bus.bus, audio(4.0, []), TimedDetector([]), tmp_path) as rig:
        result = rig.voice.record_sample(timeout_s=10)
        assert result.sample is None and result.reason == "no_speech" and rig.voice.samples() == []


@pytest.mark.parametrize(
    ("audio_in", "reason"),
    [
        (take(0.5, 1.0, 0.8), None),
        (take(0.5, 4.5, 0.8), None),  # long speech is fine here, unlike a wake sample
        (take(0.5, 0.3, 0.8), None),
        (take(0.5, 1.0, 0.8, amplitude=0.006), "too_quiet"),
        (take(0.5, 1.0, 0.8, amplitude=1.2), "too_loud"),
        (np.zeros(S, np.float32), "no_speech"),
    ],
)
def test_the_microphone_check_judges_only_the_level(audio_in: np.ndarray, reason: str | None) -> None:
    """FRS-3: speech heard; its level neither too low nor too high."""
    speech_s, level, peak, refusal = judge_level(np.clip(audio_in, -1.0, 1.0))
    assert refusal == reason
    if reason is None:
        assert speech_s > 0.2 and level is not None and peak is not None and level < peak < 0


def test_the_microphone_check_listens_once_and_keeps_nothing(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    detector = TimedDetector([at(1.6)])
    with Rig(recording_bus.bus, audio(4.0, [(1.0, 1.9)]), detector, tmp_path / "samples") as rig:
        result = rig.voice.check_microphone(timeout_s=10)
        assert result.reason is None and 0.8 < result.speech_s < 1.0
        assert result.level_db is not None and result.peak_db is not None and result.level_db > -30
        assert rig.voice.samples() == [] and rig.requests == [] and detector.resets >= 1


def test_the_microphone_check_reports_silence(recording_bus, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import tamakamo.input.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "SAMPLE_WAIT_S", 1.0)
    with Rig(recording_bus.bus, audio(4.0, []), TimedDetector([]), tmp_path) as rig:
        assert rig.voice.check_microphone(timeout_s=10).reason == "no_speech"


def test_long_speech_ends_the_microphone_check_at_the_capture_limit(recording_bus, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import tamakamo.input.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "SAMPLE_CAPTURE_MAX_S", 1.0)
    monkeypatch.setattr(pipeline_module, "SAMPLE_WAIT_S", 1.0)
    with Rig(recording_bus.bus, audio(6.0, [(0.5, 5.5)]), TimedDetector([]), tmp_path) as rig:
        result = rig.voice.check_microphone(timeout_s=10)
        assert result.reason is None and result.speech_s > 1.0


def test_the_control_check_counts_repetitions_without_an_intake(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    detector = TimedDetector([at(0.8), at(1.2), at(2.5)])  # 1.2 s is the same repetition as 0.8 s
    with Rig(recording_bus.bus, audio(6.0, []), detector, tmp_path) as rig:
        result = rig.voice.check_wake(3.0)
        assert (result.triggers, dict(result.by_detector), result.reason) == (2, {"dtw": 3}, None)
        assert rig.requests == [] and [e.state for e in recording_bus.of("input.state")] == ["idle"]


def test_a_job_waits_for_the_idle_state(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with Rig(recording_bus.bus, audio(4.0, []), TimedDetector([]), tmp_path) as rig:
        rig.pipeline._state = "command_window"  # an intake is open
        assert rig.voice.record_sample(timeout_s=2).reason == "busy"
        rig.pipeline._state = "idle"
        rig.voice.set_paused(True)
        assert rig.voice.record_sample(timeout_s=2).reason == "not_listening"
        assert rig.voice.check_wake(5).reason == "not_listening"


def test_two_jobs_cannot_overlap(recording_bus, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with Rig(recording_bus.bus, audio(8.0, []), TimedDetector([]), tmp_path) as rig:
        results: list[object] = []
        worker = threading.Thread(target=lambda: results.append(rig.voice.check_wake(3.0)))
        worker.start()
        time.sleep(0.3)
        assert rig.voice.record_sample(timeout_s=2).reason == "busy"
        worker.join(10)
        assert results and results[0].reason is None  # type: ignore[attr-defined]
