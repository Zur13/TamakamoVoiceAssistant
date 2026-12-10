# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Echo canceller ``speex`` on synthetic echo (stage 0 DLL part of V5, NFR-9, ARC-15 echo_canceller suite).

Needs the DLL built by ``tools/build_speexdsp.ps1``; without it the tests that need it are skipped, and
the "without the library the app listens" case always runs.
"""

from pathlib import Path

import numpy as np
import pytest

from tamakamo.core.clock import SessionClock
from tamakamo.input.echo import EchoStage
from tamakamo.input.providers.speex import FRAME, SpeexCanceller, create
from tamakamo.input.sources import FileSource

ROOT = Path(__file__).resolve().parents[1]
DLL = ROOT / "build" / "speexdsp" / "libspeexdsp.dll"
needs_dll = pytest.mark.skipif(not DLL.is_file(), reason="run tools/build_speexdsp.ps1 first")
RATE = 16000


def speechlike(seconds: float, seed: int) -> np.ndarray:
    """Noise shaped by a syllable envelope: broadband like speech, so the filter can adapt."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t) ** 2
    return (0.3 * envelope * rng.standard_normal(n)).astype(np.float32)


def room(ref: np.ndarray, delay: int = 40) -> np.ndarray:
    """A loudspeaker-to-microphone path: delay, a decaying tail, gain."""
    impulse = np.zeros(400, dtype=np.float32)
    impulse[delay] = 0.6
    impulse[delay + 30] = 0.25
    impulse[delay + 120] = 0.1
    return np.convolve(ref, impulse)[: ref.size].astype(np.float32)


def erle_db(before: np.ndarray, after: np.ndarray) -> float:
    return 10 * np.log10(float(np.mean(before**2)) / max(float(np.mean(after**2)), 1e-12))


@needs_dll
def test_cancels_synthetic_echo() -> None:
    canceller = SpeexCanceller(DLL)
    ref = speechlike(12.0, 1)
    mic = room(ref) + 0.001 * np.random.default_rng(2).standard_normal(ref.size).astype(np.float32)
    detect, speech = [], []
    for i in range(0, ref.size - FRAME, FRAME):
        d, s = canceller.process(mic[i : i + FRAME], ref[i : i + FRAME])
        detect.append(d)
        speech.append(s)
    detect_all, speech_all = np.concatenate(detect), np.concatenate(speech)
    tail = slice(int(6 * RATE), int(11 * RATE))  # after convergence
    shifted = slice(tail.start - FRAME, tail.stop - FRAME)  # outputs lag one frame
    assert erle_db(mic[shifted], speech_all[tail]) > 15, "linear output"
    assert erle_db(mic[shifted], detect_all[tail]) > 20, "preprocessed output"
    canceller.close()


@needs_dll
def test_lag_is_one_frame_and_reset_starts_over() -> None:
    canceller = SpeexCanceller(DLL)
    assert canceller.frame == FRAME and canceller.lag == FRAME
    impulse = np.zeros(FRAME, np.float32)
    impulse[10] = 0.5
    _, first = canceller.process(impulse, np.zeros(FRAME, np.float32))
    _, second = canceller.process(np.zeros(FRAME, np.float32), np.zeros(FRAME, np.float32))
    assert np.max(np.abs(first)) == 0.0 and abs(float(second[10]) - 0.5) < 0.05  # delayed by one frame (speex removes DC first)
    canceller.reset()
    _, after = canceller.process(np.zeros(FRAME, np.float32), np.zeros(FRAME, np.float32))
    assert np.max(np.abs(after)) == 0.0
    with pytest.raises(ValueError):
        canceller.process(np.zeros(100, np.float32), np.zeros(100, np.float32))


@needs_dll
def test_echo_stage_with_speex_cancels_placed_echo() -> None:
    """The reference placed on the microphone axis through EchoStage, then cancelled."""
    ref = speechlike(10.0, 5)
    lead = 4 * 512
    mic = np.zeros(lead + ref.size, dtype=np.float32)
    mic[lead:] = room(ref)
    stage = EchoStage(FileSource(samples=mic, tail_s=0), SessionClock(), SpeexCanceller(DLL))
    for _ in range(4):
        stage.read(0.1)
    stage.started("p", "Speakers")
    stage.chunk("p", ref)
    frames = [f for f in (stage.read(0.1) for _ in range(400)) if f is not None and f.raw.size]
    raw = np.concatenate([f.raw for f in frames])
    detect = np.concatenate([f.detect for f in frames])
    assert erle_db(raw[-3 * RATE :], detect[-3 * RATE :]) > 15
    assert stage.lag == FRAME


def test_without_the_library_the_app_listens(tmp_path: Path) -> None:
    assert create(tmp_path / "missing.dll") is None
    mic = speechlike(1.0, 9)
    stage = EchoStage(FileSource(samples=mic, tail_s=0), SessionClock(), None)
    frame = stage.read(0.1)
    assert frame is not None and np.array_equal(frame.detect, frame.raw) and stage.lag == 0
