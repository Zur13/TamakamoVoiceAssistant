# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthesiser ``piper`` (D23) against a fake ``PiperVoice``; no voice is downloaded.

The live test loads a real voice only when ``TAMAKAMO_TEST_PIPER_VOICE`` names an ``.onnx`` file.
"""

import inspect
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tamakamo.contracts.output import AudioChunk, VoiceInfo
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.registry import check_api, validate_provider_settings
from tamakamo.output.providers import piper as piper_provider
from tamakamo.output.providers.piper import (
    DESCRIPTOR,
    PiperSynthesizer,
    make_factory,
    split_voice_id,
    voice_from_setting,
    voice_id,
)

SECRET = "My bank PIN is 4711."


class FakeStore:
    """``ComponentStore`` over a dict of installed component folders."""

    def __init__(self, folders: dict[str, Path]) -> None:
        self.folders = folders

    def path(self, component_id: str) -> Path | None:
        return self.folders.get(component_id)

    def is_installed(self, component_id: str) -> bool:
        return component_id in self.folders

    def gpu_probe(self) -> None:
        return None

    def set_gpu_probe(self, result: Any) -> None:
        pass


@dataclass
class FakeSynthesisConfig:
    speaker_id: int | None = None


class FakePiperVoice:
    """Stands in for ``piper_tts.PiperVoice``: one chunk per sentence, a tone whose length follows it."""

    loads: list[tuple[Path, Path]] = []
    calls: list[tuple[str, int | None]] = []
    fail_load = False
    fail_after: int | None = None

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = SimpleNamespace(sample_rate=config["audio"]["sample_rate"], num_speakers=config["num_speakers"])

    @staticmethod
    def load(model_path: Path, config_path: Path | None = None, **kwargs: Any) -> "FakePiperVoice":
        FakePiperVoice.loads.append((Path(model_path), Path(config_path) if config_path else Path()))
        if FakePiperVoice.fail_load:
            raise RuntimeError(f"cannot load {model_path}")
        assert config_path is not None
        return FakePiperVoice(json.loads(Path(config_path).read_text(encoding="utf-8")))

    def synthesize(self, text: str, syn_config: FakeSynthesisConfig | None = None) -> Any:
        FakePiperVoice.calls.append((text, syn_config.speaker_id if syn_config else None))
        for i, sentence in enumerate(s for s in text.split(".") if s.strip()):
            if FakePiperVoice.fail_after is not None and i >= FakePiperVoice.fail_after:
                raise RuntimeError(f"onnx failed on {sentence}")
            samples = np.full(len(sentence) * 10, 0.25, dtype=np.float32)
            yield SimpleNamespace(audio_float_array=samples, sample_rate=self.config.sample_rate)


@pytest.fixture(autouse=True)
def fake_piper(monkeypatch: pytest.MonkeyPatch) -> Any:
    FakePiperVoice.loads = []
    FakePiperVoice.calls = []
    FakePiperVoice.fail_load = False
    FakePiperVoice.fail_after = None
    module = SimpleNamespace(PiperVoice=FakePiperVoice, SynthesisConfig=FakeSynthesisConfig)
    monkeypatch.setattr(piper_provider, "_piper", lambda: module)
    return module


def make_voice(root: Path, component: str, *, family: str | None = "en", code: str = "en_US", rate: int = 22050,
               speakers: int = 1, phoneme_type: str | None = None, espeak: str = "en-us") -> Path:  # fmt: skip
    folder = root / component
    folder.mkdir(parents=True)
    name = component.removeprefix("piper-")
    (folder / f"{name}.onnx").write_bytes(b"onnx")
    language: dict[str, Any] = {"code": code}
    if family is not None:
        language["family"] = family
    config: dict[str, Any] = {
        "audio": {"sample_rate": rate, "quality": "medium"},
        "espeak": {"voice": espeak},
        "language": language,
        "num_speakers": speakers,
        "speaker_id_map": {},
        "num_symbols": 256,
        "phoneme_id_map": {},
    }
    if phoneme_type is not None:
        config["phoneme_type"] = phoneme_type
    (folder / f"{name}.onnx.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "MODEL_CARD").write_text("card", encoding="utf-8")
    return folder


@pytest.fixture
def voices(tmp_path: Path) -> FakeStore:
    return FakeStore(
        {
            "piper-en_US-lessac-medium": make_voice(tmp_path, "piper-en_US-lessac-medium"),
            "piper-ru_RU-denis-medium": make_voice(tmp_path, "piper-ru_RU-denis-medium", family=None, code="ru_RU", espeak="ru"),
            "piper-it_IT-multi-medium": make_voice(tmp_path, "piper-it_IT-multi-medium", family="it", code="it_IT", rate=16000, speakers=4),
        }
    )


# --- descriptor and factory ----------------------------------------------------------------------------


def test_descriptor() -> None:
    assert (DESCRIPTOR.id, DESCRIPTOR.kind, DESCRIPTOR.api) == ("piper", "synthesizer", 1)
    check_api("synthesizer", DESCRIPTOR.id, DESCRIPTOR.api)
    assert DESCRIPTOR.api == API_VERSIONS["synthesizer"]
    assert DESCRIPTOR.locality == "local"
    assert validate_provider_settings(DESCRIPTOR, {}) == ({}, [])


def test_factory(voices: FakeStore) -> None:
    synth = make_factory(voices, ["piper-en_US-lessac-medium"])({})
    assert isinstance(synth, PiperSynthesizer)
    assert [v.voice_id for v in synth.voices()] == ["piper-en_US-lessac-medium"]


# --- voice ids -------------------------------------------------------------------------------------------


def test_voice_ids_carry_the_speaker() -> None:
    assert voice_id("piper-it_IT-multi-medium") == "piper-it_IT-multi-medium"
    assert voice_id("piper-it_IT-multi-medium", 3) == "piper-it_IT-multi-medium#3"
    assert split_voice_id("piper-it_IT-multi-medium#3") == ("piper-it_IT-multi-medium", 3)
    assert split_voice_id("piper-en_US-lessac-medium") == ("piper-en_US-lessac-medium", None)
    assert split_voice_id("odd#name") == ("odd#name", None)
    assert voice_from_setting("piper-en_US-lessac-medium") == "piper-en_US-lessac-medium"
    assert voice_from_setting({"id": "piper-it_IT-multi-medium", "speaker": 0}) == "piper-it_IT-multi-medium#0"
    assert voice_from_setting({"id": "piper-it_IT-multi-medium"}) == "piper-it_IT-multi-medium"
    assert voice_from_setting({"id": "x", "speaker": True}) == "x"
    assert voice_from_setting({}) is None and voice_from_setting("") is None and voice_from_setting(None) is None


# --- voices ----------------------------------------------------------------------------------------------


def test_voices_lists_the_installed_ones_from_their_configs(voices: FakeStore, tmp_path: Path) -> None:
    voices.folders["piper-broken"] = tmp_path / "broken"
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "broken.onnx").write_bytes(b"x")
    (tmp_path / "broken" / "broken.onnx.json").write_text("{not json", encoding="utf-8")
    voices.folders["piper-zh_CN-huayan-medium"] = make_voice(tmp_path, "piper-zh_CN-huayan-medium", family="zh", phoneme_type="pinyin")
    synth = PiperSynthesizer(
        voices,
        lambda: [
            "piper-en_US-lessac-medium",
            "piper-ru_RU-denis-medium",
            "piper-it_IT-multi-medium#2",
            "piper-it_IT-multi-medium",
            "piper-not-installed",
            "piper-broken",
            "piper-zh_CN-huayan-medium",
        ],
    )
    assert synth.voices() == [
        VoiceInfo("piper-en_US-lessac-medium", "en", 22050, 1),
        VoiceInfo("piper-ru_RU-denis-medium", "ru", 22050, 1),
        VoiceInfo("piper-it_IT-multi-medium", "it", 16000, 4),
    ]
    assert FakePiperVoice.loads == []  # listing never loads a model


def test_voices_reads_the_ids_each_time(voices: FakeStore) -> None:
    ids = ["piper-en_US-lessac-medium"]
    synth = PiperSynthesizer(voices, lambda: ids)
    assert len(synth.voices()) == 1
    ids.append("piper-ru_RU-denis-medium")
    assert len(synth.voices()) == 2


# --- synthesis -----------------------------------------------------------------------------------------


def test_synthesis_yields_a_chunk_per_sentence_and_loads_once(voices: FakeStore) -> None:
    synth = PiperSynthesizer(voices, ["piper-en_US-lessac-medium"])
    chunks = list(synth.synthesize("Hello there. How are you.", "piper-en_US-lessac-medium"))
    assert len(chunks) == 2
    assert all(isinstance(c, AudioChunk) and c.sample_rate == 22050 for c in chunks)
    assert all(c.samples.dtype == np.float32 and c.samples.ndim == 1 for c in chunks)
    assert chunks[0].samples.size == len("Hello there") * 10
    list(synth.synthesize("Again.", "piper-en_US-lessac-medium"))
    assert len(FakePiperVoice.loads) == 1
    model, config = FakePiperVoice.loads[0]
    assert model.name == "en_US-lessac-medium.onnx" and config.name == "en_US-lessac-medium.onnx.json"


def test_a_voice_loads_lazily_on_first_use(voices: FakeStore) -> None:
    synth = PiperSynthesizer(voices, ["piper-en_US-lessac-medium"])
    assert FakePiperVoice.loads == []
    it = synth.synthesize("One.", "piper-en_US-lessac-medium")
    assert FakePiperVoice.loads == []  # a generator: nothing happens before it is read
    assert len(list(it)) == 1 and len(FakePiperVoice.loads) == 1


def test_a_speaker_of_a_multi_speaker_voice(voices: FakeStore, caplog: pytest.LogCaptureFixture) -> None:
    synth = PiperSynthesizer(voices)
    list(synth.synthesize("Ciao.", "piper-it_IT-multi-medium#2"))
    list(synth.synthesize("Ciao.", "piper-it_IT-multi-medium"))
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.providers.piper"):
        list(synth.synthesize("Ciao.", "piper-it_IT-multi-medium#9"))  # the voice has 4
    list(synth.synthesize("Hello.", "piper-en_US-lessac-medium#1"))  # single speaker: ignored
    assert [speaker for _, speaker in FakePiperVoice.calls] == [2, None, None, None]
    assert "speaker_out_of_range" in caplog.text


def test_a_missing_voice_yields_nothing(voices: FakeStore, caplog: pytest.LogCaptureFixture) -> None:
    synth = PiperSynthesizer(voices)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.providers.piper"):
        assert list(synth.synthesize(SECRET, "piper-not-installed")) == []
        assert list(synth.synthesize(SECRET, "piper-not-installed")) == []
    assert caplog.text.count("voice_not_installed") == 1
    assert SECRET not in caplog.text and "4711" not in caplog.text


def test_a_voice_that_fails_to_load_yields_nothing_and_is_not_retried(voices: FakeStore, caplog: pytest.LogCaptureFixture) -> None:
    FakePiperVoice.fail_load = True
    synth = PiperSynthesizer(voices)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.providers.piper"):
        assert list(synth.synthesize(SECRET, "piper-en_US-lessac-medium")) == []
        assert list(synth.synthesize(SECRET, "piper-en_US-lessac-medium")) == []
    assert len(FakePiperVoice.loads) == 1
    assert "voice_load_failed" in caplog.text and "RuntimeError" in caplog.text
    assert SECRET not in caplog.text and "4711" not in caplog.text
    # a new model file (reinstalled component) is tried again
    FakePiperVoice.fail_load = False
    model = voices.folders["piper-en_US-lessac-medium"] / "en_US-lessac-medium.onnx"
    model.write_bytes(b"a new model")
    assert len(list(synth.synthesize("Fine.", "piper-en_US-lessac-medium"))) == 1


def test_a_failure_during_synthesis_keeps_what_was_yielded(voices: FakeStore, caplog: pytest.LogCaptureFixture) -> None:
    FakePiperVoice.fail_after = 1
    synth = PiperSynthesizer(voices)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.providers.piper"):
        chunks = list(synth.synthesize("First sentence. " + SECRET, "piper-en_US-lessac-medium"))
    assert len(chunks) == 1
    assert "synthesis_failed" in caplog.text
    assert "4711" not in caplog.text and "bank" not in caplog.text


def test_an_unsupported_phoneme_type_is_refused(voices: FakeStore, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    voices.folders["piper-zh_CN-huayan-medium"] = make_voice(tmp_path, "piper-zh_CN-huayan-medium", family="zh", phoneme_type="pinyin")
    synth = PiperSynthesizer(voices)
    with caplog.at_level(logging.WARNING, logger="tamakamo.output.providers.piper"):
        assert list(synth.synthesize("你好。", "piper-zh_CN-huayan-medium")) == []
    assert FakePiperVoice.loads == []  # never loaded: it would download a model on first use
    assert "unsupported_phoneme_type" in caplog.text


def test_release_drops_a_loaded_voice(voices: FakeStore) -> None:
    synth = PiperSynthesizer(voices)
    list(synth.synthesize("One.", "piper-en_US-lessac-medium"))
    synth.release("piper-en_US-lessac-medium")
    list(synth.synthesize("Two.", "piper-en_US-lessac-medium"))
    assert len(FakePiperVoice.loads) == 2


def test_piper_debug_log_with_text_is_held_back(voices: FakeStore) -> None:
    logging.getLogger("piper_tts").setLevel(logging.NOTSET)
    list(PiperSynthesizer(voices).synthesize("One.", "piper-en_US-lessac-medium"))
    assert logging.getLogger("piper_tts").level == logging.INFO


# --- the real package ----------------------------------------------------------------------------------


def test_the_installed_piper_tts_has_the_api_the_provider_uses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # the real module
    piper_tts = piper_provider._piper()
    load = inspect.signature(piper_tts.PiperVoice.load).parameters
    assert {"model_path", "config_path", "download_dir"} <= set(load)
    assert "syn_config" in inspect.signature(piper_tts.PiperVoice.synthesize).parameters
    assert piper_tts.SynthesisConfig(speaker_id=3).speaker_id == 3
    fields = {f for f in piper_tts.AudioChunk.__dataclass_fields__}
    assert {"audio_float_array", "sample_rate"} <= fields


@pytest.mark.skipif(not os.environ.get("TAMAKAMO_TEST_PIPER_VOICE"), reason="set TAMAKAMO_TEST_PIPER_VOICE to an .onnx voice")
def test_live_voice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    model = Path(os.environ["TAMAKAMO_TEST_PIPER_VOICE"])
    folder = tmp_path / "piper-live"
    folder.mkdir()
    shutil.copy(model, folder / model.name)
    shutil.copy(model.with_name(model.name + ".json"), folder / (model.name + ".json"))
    synth = PiperSynthesizer(FakeStore({"piper-live": folder}), ["piper-live"])
    (info,) = synth.voices()
    chunks = list(synth.synthesize("Hello. This is a test.", "piper-live"))
    assert len(chunks) >= 1
    assert all(c.sample_rate == info.sample_rate and c.samples.dtype == np.float32 for c in chunks)
    assert sum(c.samples.size for c in chunks) > info.sample_rate // 2
