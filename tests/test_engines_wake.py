# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract suite of the provider kind ``wake_detector`` (ARC-15): the fake always; ``dtw`` and
``sherpa_kws`` when ``TAMAKAMO_TEST_MODELS`` holds their models and ``TAMAKAMO_TEST_AUDIO`` the
prototype's synthesised ``testdata`` (wake pieces "Эй Тамака́мо", samples in ``templates``).

The suite feeds audio as the pipeline does: frames with their first-sample positions, and, for a detector
that has it, ``on_speech_onset(preroll, position)`` after 0.5 s without speech.
"""

import shutil
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from engines import audio as A
from engines.fakes import WAKE_HZ, FakeVad, FakeWakeDetector

from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import Detection, Vad, WakeDetector
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.registry import validate_provider_settings
from tamakamo.input.providers import dtw, sherpa_kws

ONSET_SILENCE = int(0.5 * A.SR)
PREROLL = int(0.7 * A.SR)


def run(detector: WakeDetector, audio: np.ndarray, start: int = 0, block: int = 512, vad: Vad | None = None) -> list[Detection]:
    """Feed like the pipeline; ``vad`` (default: a level detector) drives ``on_speech_onset``."""
    onset = getattr(detector, "on_speech_onset", None)
    vad = vad or FakeVad(0.005)
    vad.reset()
    silent = ONSET_SILENCE
    hits = []
    for offset, frame in A.frames(audio, block):
        position = start + offset
        if onset is not None:
            if vad.speech_prob(frame) >= 0.5:
                if silent >= ONSET_SILENCE:
                    onset(audio[max(0, offset - PREROLL) : offset], position)
                silent = 0
            else:
                silent += frame.size
        found = detector.feed(frame, position)
        if found is not None:
            hits.append(found)
    return hits


def _spaced(parts: list[np.ndarray], gap: float = 1.0) -> np.ndarray:
    out = [A.silence(gap)]
    for part in parts:
        out += [part, A.silence(gap)]
    return A.join(*out)


def _ka_pieces(voice: str | None = None) -> list[A.Piece]:
    root = A.need_audio()
    return [p for p in A.pieces(root) if p.wake_stress == "ka" and p.wake_only and (voice is None or voice in p.voice)]


# --- implementations ------------------------------------------------------------------------------


@dataclass
class WakeCase:
    make: Callable[[], WakeDetector]
    positive: Callable[[], np.ndarray]
    """Audio with the wake phrase, several times between pauses."""


def _fake_positive() -> np.ndarray:
    return _spaced([A.tone(WAKE_HZ, 0.5), A.tone(WAKE_HZ, 0.6)])


def _templates(tmp: Path, name: str = "pavel-s3") -> Path:
    root = A.need_audio()
    target = tmp / name
    shutil.copytree(root / "templates" / name, target, dirs_exist_ok=True)
    return target


@pytest.fixture(scope="module")
def samples_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _templates(tmp_path_factory.mktemp("wake"))


def _dtw_maker(samples: Callable[[], Path]) -> Callable[[], WakeDetector]:
    def make() -> WakeDetector:
        model = A.need_model("embedding")
        return dtw.create({}, model, samples())

    return make


def _kws() -> WakeDetector:
    return sherpa_kws.create({}, A.need_model("kws-gigaspeech"), A.model("kws-zh-en"))


def _wake_audio(voice: str | None, count: int) -> Callable[[], np.ndarray]:
    def make() -> np.ndarray:
        return _spaced([A.read_wav(p.path) for p in _ka_pieces(voice)[:count]])

    return make


@pytest.fixture(params=["fake", "dtw", "sherpa_kws"])
def case(request: pytest.FixtureRequest, tmp_path: Path) -> WakeCase:
    if request.param == "fake":
        return WakeCase(FakeWakeDetector, _fake_positive)
    if request.param == "dtw":
        return WakeCase(_dtw_maker(lambda: _templates(tmp_path)), _wake_audio("Pavel", 4))
    return WakeCase(_kws, _wake_audio(None, 8))


# --- the suite ------------------------------------------------------------------------------------


def test_name(case: WakeCase) -> None:
    detector = case.make()
    assert isinstance(detector.name, str) and detector.name


def test_silence_and_faint_noise_never_trigger(case: WakeCase) -> None:
    detector = case.make()
    assert run(detector, A.join(A.silence(2.0), A.noise(3.0, 0.002, 5))) == []
    assert detector.feed(np.zeros(0, dtype=np.float32), 0) is None


def test_detects_the_phrase_with_valid_fields(case: WakeCase) -> None:
    detector = case.make()
    audio = case.positive()
    start = 123_456
    hits = run(detector, audio, start)
    assert hits, "the wake phrase was not detected"
    for hit in hits:
        assert hit.detector == detector.name
        assert start <= hit.position <= start + audio.size
        assert isinstance(hit.score, float)
        assert hit.phrase_end is None or start <= hit.phrase_end <= hit.position
        assert hit.sample is None or isinstance(hit.sample, str)


def test_reset_replays_identically_and_positions_follow_the_input(case: WakeCase) -> None:
    detector = case.make()
    audio = case.positive()
    first = [h.position for h in run(detector, audio, 0)]
    detector.reset()
    again = [h.position - 50_000 for h in run(detector, audio, 50_000)]
    assert first and first == again


def test_frame_size_is_free(case: WakeCase) -> None:
    audio = case.positive()
    for block in (160, 1024):
        assert run(case.make(), audio, 0, block), f"no detection with frames of {block}"


# --- dtw ------------------------------------------------------------------------------------------


def test_dtw_distance() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((10, 96)).astype(np.float32)
    b = rng.standard_normal((12, 96)).astype(np.float32)
    assert dtw.dtw_distance(a, a) == pytest.approx(0.0, abs=1e-6)
    assert dtw.dtw_distance(a, 3.0 * a) == pytest.approx(0.0, abs=1e-6)  # cosine: scale-free
    assert dtw.dtw_distance(a, b) > 0.3
    stretched = np.repeat(a, 2, axis=0)
    assert dtw.dtw_distance(stretched, a) < 0.01  # warping absorbs a slower phrase


def _write(path: Path, audio: np.ndarray, rate: int = A.SR, channels: int = 1) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def test_read_wav(tmp_path: Path) -> None:
    signal = A.tone(440, 0.1, 0.5)
    _write(tmp_path / "mono.wav", signal)
    _write(tmp_path / "stereo.wav", signal, channels=2)
    _write(tmp_path / "8k.wav", signal, rate=8000)
    assert np.allclose(dtw.read_wav(tmp_path / "mono.wav"), signal, atol=1e-4)
    assert np.allclose(dtw.read_wav(tmp_path / "stereo.wav"), signal, atol=1e-4)
    with pytest.raises(ValueError):
        dtw.read_wav(tmp_path / "8k.wav")


def test_dtw_descriptor() -> None:
    d = dtw.DESCRIPTOR
    assert (d.id, d.kind, d.api) == ("dtw", "wake_detector", API_VERSIONS["wake_detector"])
    assert d.requires_components == ("wake_embedding",)
    values, errors = validate_provider_settings(d, {})
    assert errors == [] and values == {"threshold": 0.08, "rms_gate": 0.005}


def test_dtw_without_samples_never_triggers(tmp_path: Path) -> None:
    detector = dtw.create({}, A.need_model("embedding"), tmp_path / "none")
    assert detector.count == 0
    assert run(detector, _wake_audio("Pavel", 4)()) == []


def test_dtw_reload_skips_bad_samples(tmp_path: Path) -> None:
    folder = _templates(tmp_path)
    detector = dtw.create({}, A.need_model("embedding"), folder)
    assert detector.count == 3
    (folder / "broken.wav").write_bytes(b"RIFF....nothing")
    _write(folder / "8k.wav", A.tone(440, 0.5), rate=8000)
    assert detector.reload_samples() == 3
    for path in folder.glob("*.wav"):
        path.unlink()
    assert detector.reload_samples() == 0
    assert run(detector, _wake_audio("Pavel", 2)()) == []


def test_dtw_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ProviderError) as info:
        dtw.create({}, tmp_path, tmp_path)
    assert info.value.code == "no_model"


def test_dtw_live_rates(samples_dir: Path) -> None:
    """Pavel's KA-stressed samples: the same voice, the other voice, and speech without the phrase."""
    detector = dtw.create({}, A.need_model("embedding"), samples_dir)
    root = A.need_audio()
    sample_files = {p.name for p in samples_dir.glob("*.wav")}
    rows = []
    for label, chosen in (
        ("pavel KA", [p for p in _ka_pieces("Pavel")]),
        ("irina KA", [p for p in _ka_pieces("Irina")]),
    ):
        caught = 0
        for piece in chosen:
            detector.reset()
            caught += bool(run(detector, A.join(A.silence(0.8), A.read_wav(piece.path), A.silence(0.8))))
        rows.append(f"{label} {caught}/{len(chosen)}")
        if label == "pavel KA":
            assert caught >= 0.8 * len(chosen)
    others = [p for p in A.pieces(root) if p.wake_stress is None]
    false = 0
    for piece in others:
        detector.reset()
        false += bool(run(detector, A.join(A.silence(0.8), A.read_wav(piece.path), A.silence(0.8))))
    rows.append(f"pieces without the phrase that triggered {false}/{len(others)}")
    print(f"\ndtw ({len(sample_files)} samples of pavel-s3): " + "; ".join(rows))
    assert false <= 0.1 * len(others)


# --- sherpa_kws -----------------------------------------------------------------------------------


def test_kws_descriptor() -> None:
    d = sherpa_kws.DESCRIPTOR
    assert (d.id, d.kind, d.api) == ("sherpa_kws", "wake_detector", API_VERSIONS["wake_detector"])
    assert d.requires_components == ("wake_kws",)
    values, errors = validate_provider_settings(d, {})
    assert errors == []
    assert values == {
        "gigaspeech": {"threshold": 0.1, "score": 2.0, "max_active_paths": 8},
        "zh_en": {"threshold": 0.15, "score": 1.5, "max_active_paths": 16},
    }
    assert all(s.advanced for s in d.settings)


@pytest.mark.parametrize("path", [sherpa_kws.GIGASPEECH_KEYWORDS, sherpa_kws.ZH_EN_KEYWORDS], ids=lambda p: p.name)
def test_shipped_keywords_spell_the_phrase(path: Path) -> None:
    """A6: "Hey Tamakamo" with and without the initial "h"; the phone file stresses KA."""
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = [line.split() for line in raw.decode("utf-8").splitlines() if line.strip()]
    labels = [p for line in lines for p in line if p.startswith("@")]
    assert len(labels) == len(lines) == len(set(labels))
    tokens = [" ".join(p for p in line if not p.startswith("@")) for line in lines]
    if path == sherpa_kws.GIGASPEECH_KEYWORDS:
        assert any(t.startswith("▁HE Y ▁TA") for t in tokens)
        assert any(t.startswith("▁E Y ▁TA") for t in tokens)
    else:
        assert any(t.startswith("HH EY1") and "K AA1" in t for t in tokens)
        assert any(t.startswith("EY1") and "K AA1" in t for t in tokens)


def _tokens(tmp_path: Path, units: list[str]) -> Path:
    path = tmp_path / "tokens.txt"
    path.write_text("".join(f"{u} {i}\n" for i, u in enumerate(units)), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("content", "ok"),
    [
        ("A B @ab\n\nB A @ba\n", True),
        ("﻿A B @ab\n", False),  # BOM
        ("A C @ac\n", False),  # unknown token
        ("A B\n", False),  # no label
        ("A B @x @y\n", False),  # two labels
        ("\n", False),  # nothing
    ],
)
def test_check_keywords(tmp_path: Path, content: str, ok: bool) -> None:
    keywords = tmp_path / "k.txt"
    keywords.write_bytes(content.encode("utf-8"))
    tokens = _tokens(tmp_path, ["A", "B"])
    if ok:
        assert sherpa_kws.check_keywords(keywords, tokens) == ["ab", "ba"]
    else:
        with pytest.raises(ProviderError):
            sherpa_kws.check_keywords(keywords, tokens)


def test_model_file_choice(tmp_path: Path) -> None:
    for name in (
        "encoder-chunk-16-left-64.onnx",
        "encoder-chunk-16-left-64.int8.onnx",
        "encoder-chunk-8-left-64.int8.onnx",
        "decoder-chunk-8-left-64.onnx",
        "decoder-chunk-8-left-64.int8.onnx",
    ):
        (tmp_path / name).write_bytes(b"")
    assert sherpa_kws.find_model_file(tmp_path, "encoder").name == "encoder-chunk-8-left-64.int8.onnx"
    assert sherpa_kws.find_model_file(tmp_path, "decoder").name == "decoder-chunk-8-left-64.onnx"
    with pytest.raises(ProviderError):
        sherpa_kws.find_model_file(tmp_path, "joiner")


def test_kws_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ProviderError) as info:
        sherpa_kws.create({}, tmp_path)
    assert info.value.code == "no_model"


def test_kws_broken_optional_model_is_left_out(tmp_path: Path) -> None:
    detector = sherpa_kws.create({}, A.need_model("kws-gigaspeech"), tmp_path)
    assert detector.models == ["gigaspeech"]


def test_shipped_keywords_match_the_models() -> None:
    for folder, keywords in (("kws-gigaspeech", sherpa_kws.GIGASPEECH_KEYWORDS), ("kws-zh-en", sherpa_kws.ZH_EN_KEYWORDS)):
        root = A.need_model(folder)
        tokens = next(iter(sorted(root.rglob("tokens.txt"))))
        assert sherpa_kws.check_keywords(keywords, tokens)


def _lookalikes(root: Path) -> list[A.Piece]:
    """Speech without the phrase that sounds most like it («эй там Макар пришёл», «тамада ...»), and Italian."""
    return [p for p in A.pieces(root) if p.wake_stress is None and (p.plain.startswith("эй") or "там" in p.plain or p.italian)]


@pytest.fixture(scope="module")
def live_vad() -> Iterator[Vad]:
    from tamakamo.input.providers import silero

    yield silero.create({}, A.need_model("vad"))


def _session(chosen: list[A.Piece], seed: int = 3) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The pieces in one continuous stream with pauses of 1.0-1.8 s, and where each piece lies."""
    rng = np.random.default_rng(seed)
    parts, spans, position = [A.silence(1.0)], [], int(1.0 * A.SR)
    for piece in chosen:
        audio = A.read_wav(piece.path)
        spans.append((position, position + audio.size))
        gap = A.silence(float(rng.uniform(1.0, 1.8)))
        parts += [audio, gap]
        position += audio.size + gap.size
    return A.join(*parts), spans


def _spans_hit(hits: list[Detection], spans: list[tuple[int, int]], late: float = 0.8) -> int:
    return sum(any(begin <= h.position <= end + int(late * A.SR) for h in hits) for begin, end in spans)


@pytest.mark.parametrize("models", ["gigaspeech", "gigaspeech+zh_en"])
def test_kws_live_rates(models: str, live_vad: Vad) -> None:
    """KA-stressed wake pieces in one continuous session, with and without the onset stream (driven by
    Silero as in the pipeline), and triggers on look-alike speech."""
    zh_en = A.need_model("kws-zh-en") if "zh_en" in models else None
    detector = sherpa_kws.create({}, A.need_model("kws-gigaspeech"), zh_en)
    root = A.need_audio()
    wake_audio, wake_spans = _session([p for p in A.pieces(root) if p.wake_stress == "ka"])
    other_audio, other_spans = _session(_lookalikes(root))

    detector.reset()
    with_onset = _spans_hit(run(detector, wake_audio, vad=live_vad), wake_spans)
    detector.reset()
    plain = [hit for offset, frame in A.frames(wake_audio) if (hit := detector.feed(frame, offset)) is not None]
    without = _spans_hit(plain, wake_spans)
    detector.reset()
    false_hits = run(detector, other_audio, vad=live_vad)
    false = len(false_hits)
    print(
        f"\nsherpa_kws {models}: KA wake pieces caught {with_onset}/{len(wake_spans)} with the onset stream, "
        f"{without}/{len(wake_spans)} without; {false} triggers in {len(other_spans)} look-alike pieces "
        f"({other_audio.size / A.SR:.0f} s)"
    )
    assert with_onset >= without
    assert with_onset >= (0.6 if zh_en else 0.3) * len(wake_spans)
    assert false <= 0.1 * len(other_spans)
