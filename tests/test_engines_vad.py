# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract suite of the provider kind ``vad`` (ARC-15): the fake always, ``silero`` with models.

``silero`` runs when ``TAMAKAMO_TEST_MODELS`` holds ``vad/silero_vad.onnx``; checks on speech need
``TAMAKAMO_TEST_AUDIO`` (the prototype's synthesised ``testdata``) for ``silero``.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from engines import audio as A
from engines.fakes import FakeVad

from tamakamo.contracts.input import Vad
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.registry import validate_provider_settings
from tamakamo.input.providers import silero

THRESHOLD = 0.5  # the pipeline's reading of speech_prob


@dataclass
class VadCase:
    make: Callable[[], Vad]
    speech: Callable[[], list[np.ndarray]]
    """Utterances with speech, each between pauses."""


def _fake_speech() -> list[np.ndarray]:
    return [A.join(A.silence(0.5), A.tone(300, 0.8), A.silence(0.5)), A.join(A.silence(0.3), A.noise(0.6, 0.1, 7), A.silence(0.5))]


def _real_speech() -> list[np.ndarray]:
    root = A.need_audio()
    chosen = [p for p in A.pieces(root) if not p.italian][:: 12][:8]
    return [A.join(A.silence(0.5), A.read_wav(p.path), A.silence(0.5)) for p in chosen]


def _silero() -> Vad:
    return silero.create({}, A.need_model("vad"))


CASES = {
    "fake": VadCase(FakeVad, _fake_speech),
    "silero": VadCase(_silero, _real_speech),
}


@pytest.fixture(params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> VadCase:
    return CASES[request.param]


def _probs(vad: Vad, audio: np.ndarray, size: int = 512) -> list[float]:
    return [vad.speech_prob(frame) for _, frame in A.frames(audio, size)]


def test_probability_for_any_frame_size(case: VadCase) -> None:
    vad = case.make()
    for size in (0, 1, 100, 511, 512, 1000, 1600, 4096):
        value = vad.speech_prob(A.noise(size / A.SR, 0.01, size))
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0


def test_silence_and_faint_noise_are_not_speech(case: VadCase) -> None:
    vad = case.make()
    assert max(_probs(vad, A.silence(2.0))) < THRESHOLD
    assert max(_probs(vad, A.noise(2.0, 0.001, 3))) < THRESHOLD


def test_speech_is_found_and_ends(case: VadCase) -> None:
    vad = case.make()
    for utterance in case.speech():
        vad.reset()
        probs = _probs(vad, utterance)
        assert max(probs) >= THRESHOLD
        assert probs[-1] < THRESHOLD, "speech must end in the pause after it"


def test_reset_gives_a_fresh_detector(case: VadCase) -> None:
    vad = case.make()
    utterance = case.speech()[0]
    probs = _probs(vad, utterance[: utterance.size - int(0.4 * A.SR)])  # stop inside speech or just after
    assert max(probs) >= THRESHOLD
    vad.reset()
    assert vad.speech_prob(A.silence(0.032)) < THRESHOLD


def test_frame_size_does_not_change_the_answer(case: VadCase) -> None:
    """Buffered windows: frames of 160 and of 512 samples see the same speech."""
    utterance = case.speech()[0]
    a = _probs(case.make(), utterance, 160)
    b = _probs(case.make(), utterance, 512)
    assert (max(a) >= THRESHOLD) == (max(b) >= THRESHOLD)


# --- silero specifics -----------------------------------------------------------------------------


def test_descriptor() -> None:
    d = silero.DESCRIPTOR
    assert (d.id, d.kind, d.api) == ("silero", "vad", API_VERSIONS["vad"])
    assert d.requires_components == ("vad",)
    values, errors = validate_provider_settings(d, {})
    assert errors == []
    assert values == {"threshold": 0.5, "min_speech_s": 0.1, "min_silence_s": 0.1}
    assert all(s.advanced for s in d.settings)


def test_missing_model_is_a_provider_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from tamakamo.contracts.errors import ProviderError

    with pytest.raises(ProviderError) as info:
        silero.create({}, tmp_path)
    assert info.value.code == "no_model"


def test_silero_live_rates() -> None:
    """Live numbers: share of speech pieces with speech found; speech frames in silence and noise."""
    vad = _silero()
    root = A.need_audio()
    chosen = [p for p in A.pieces(root)]
    found = 0
    for piece in chosen:
        vad.reset()
        if max(_probs(vad, A.join(A.silence(0.3), A.read_wav(piece.path), A.silence(0.3)))) >= THRESHOLD:
            found += 1
    vad.reset()
    quiet = sum(p >= THRESHOLD for p in _probs(vad, A.join(A.silence(5.0), A.noise(5.0, 0.003, 11))))
    print(f"\nsilero: speech found in {found}/{len(chosen)} pieces; {quiet} speech frames in 10 s of silence and noise")
    assert found == len(chosen)
    assert quiet == 0
