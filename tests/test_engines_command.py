# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract suite of the provider kind ``command_recognizer`` (ARC-15), and the ``vosk`` provider.

The fake runs always. ``vosk`` runs when ``TAMAKAMO_TEST_MODELS`` holds ``vosk-small-ru``; spoken phrases
come from the Piper voices of that folder (``piper-denis``, ``piper-dmitri``), recorded speech from
``TAMAKAMO_TEST_AUDIO`` (the prototype's synthesised ``testdata``). The guard and grammar rules are also
tested without models on the pure functions ``build_grammar`` and ``judge``.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml
from engines import audio as A
from engines.fakes import FakeCommandRecognizer

from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import CommandRecognizer, CommandResult
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.registry import validate_provider_settings
from tamakamo.input.phrases import normalize
from tamakamo.input.providers import vosk as V

ROOT = Path(__file__).resolve().parents[1]
RU = yaml.safe_load((ROOT / "builtin" / "ru.yaml").read_text(encoding="utf-8"))
BUILTIN = [p for command in RU["commands"].values() for p in command["phrases"]]
TRAPS = list(RU["trap_words"])
PHRASES = ["проверка звука", "ещё раз", "задать вопрос", "объясни подробнее", "хватит"]
MADE_UP = "бзыщмяк"
START = 48_000


@dataclass
class CommandCase:
    recognizer: CommandRecognizer
    speak: Callable[[str], np.ndarray]


def _fake_case() -> CommandCase:
    vocabulary = {w for p in BUILTIN for w in normalize(p).split()}
    tones = {FakeCommandRecognizer.tone_for(p) for p in PHRASES}
    assert len(tones) == len(PHRASES), "two test phrases share a tone"
    return CommandCase(FakeCommandRecognizer(vocabulary), lambda phrase: A.tone(FakeCommandRecognizer.tone_for(phrase), 0.6))


@pytest.fixture(scope="module")
def vosk_recognizer() -> Iterator[V.VoskCommandRecognizer]:
    yield V.create({}, A.need_model("vosk-small-ru"))


def _say(phrase: str) -> np.ndarray:
    return A.need_speakers()[0].say(phrase)


@pytest.fixture(params=["fake", "vosk"])
def case(request: pytest.FixtureRequest) -> CommandCase:
    if request.param == "fake":
        return _fake_case()
    return CommandCase(request.getfixturevalue("vosk_recognizer"), _say)


def listen(recognizer: CommandRecognizer, audio: np.ndarray, start: int = START, block: int = 512) -> tuple[CommandResult | None, str, int]:
    """One command window as the pipeline runs it: ``(result, "feed" or "finish", samples fed)``."""
    recognizer.start(start)
    fed = 0
    for _, frame in A.frames(audio, block):
        fed += frame.size
        result = recognizer.feed(frame)
        assert isinstance(recognizer.partial(), str)
        if result is not None:
            return result, "feed", fed
    return recognizer.finish(), "finish", fed


def _utterance(case: CommandCase, phrase: str, before: float = 0.4, after: float = 1.2) -> np.ndarray:
    return A.join(A.silence(before), case.speak(phrase), A.silence(after))


# --- the suite ------------------------------------------------------------------------------------


def test_silence_gives_no_phrase(case: CommandCase) -> None:
    case.recognizer.set_phrases(PHRASES, TRAPS)
    result, _, _ = listen(case.recognizer, A.silence(2.0))
    assert result is None or result.phrase is None


def test_each_phrase_is_recognised_with_its_end(case: CommandCase) -> None:
    case.recognizer.set_phrases(PHRASES, TRAPS)
    for phrase in PHRASES:
        audio = _utterance(case, phrase)
        result, _, fed = listen(case.recognizer, audio)
        assert result is not None and result.phrase is not None, phrase
        assert normalize(result.phrase) == normalize(phrase)
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.heard, str)
        assert result.end is not None
        speech_end = START + audio.size - int(1.2 * A.SR)
        assert START < result.end <= START + fed
        assert abs(result.end - speech_end) < 0.3 * A.SR, "the end must be the end of the last word"


def test_a_result_from_feed_is_a_phrase_of_the_grammar(case: CommandCase) -> None:
    case.recognizer.set_phrases(PHRASES, TRAPS)
    result, how, _ = listen(case.recognizer, _utterance(case, PHRASES[0]))
    assert result is not None
    assert result.phrase in PHRASES


def test_finish_closes_the_window(case: CommandCase) -> None:
    recognizer = case.recognizer
    recognizer.set_phrases(PHRASES, TRAPS)
    recognizer.start(0)
    recognizer.feed(A.silence(0.5))
    first = recognizer.finish()
    assert first is None or first.phrase is None
    assert recognizer.finish() is None
    result, _, _ = listen(recognizer, _utterance(case, PHRASES[1]))
    assert result is not None and normalize(result.phrase or "") == normalize(PHRASES[1])


def test_set_phrases_rebuilds_the_grammar(case: CommandCase) -> None:
    recognizer = case.recognizer
    recognizer.set_phrases(["проверка звука"], TRAPS)
    result, _, _ = listen(recognizer, _utterance(case, "ещё раз"))
    assert result is None or result.phrase is None or normalize(result.phrase) != "ещё раз"
    recognizer.set_phrases(["ещё раз"], [])
    result, _, _ = listen(recognizer, _utterance(case, "ещё раз"))
    assert result is not None and result.phrase == "ещё раз"


def test_unknown_words(case: CommandCase) -> None:
    assert case.recognizer.unknown_words(["ещё", "Ещё", "раз", MADE_UP, "проверка"]) == [MADE_UP]
    assert case.recognizer.unknown_words([]) == []


def test_empty_frames_are_harmless(case: CommandCase) -> None:
    case.recognizer.set_phrases(PHRASES, TRAPS)
    case.recognizer.start(0)
    assert case.recognizer.feed(np.zeros(0, dtype=np.float32)) is None
    case.recognizer.finish()


# --- grammar and guard without a model ------------------------------------------------------------


def _known(vocabulary: set[str]) -> Callable[[str], bool]:
    return lambda word: word in vocabulary


def test_grammar_holds_phrases_unk_copies_and_trap_words() -> None:
    vocabulary = {"проверка", "звука", "стоп", "и", "в", "не", "глагола"}
    grammar = V.build_grammar(
        ["Проверка звука!", "стоп", "проверка звука", "спряжение глагола", ""],
        ["и", "в", "И", "стоп", "неизвестное", "не"],
        _known(vocabulary),
        4,
    )
    assert [p.original for p in grammar.phrases] == ["Проверка звука!", "стоп"]
    assert [p.strict for p in grammar.phrases] == [False, True]
    assert grammar.left_out == 1  # «спряжение» is outside the vocabulary
    assert grammar.entries == ("проверка звука", "стоп", *(["[unk]"] * 8), "и", "в", "не")


def test_grammar_keeps_at_least_four_unk_copies_per_phrase() -> None:
    grammar = V.build_grammar(["a", "b", "c"], [], _known({"a", "b", "c"}), 1)
    assert grammar.entries.count("[unk]") == 12
    grammar = V.build_grammar(["a"], [], _known({"a"}), 6)
    assert grammar.entries.count("[unk]") == 6
    assert V.build_grammar([], [], _known(set()), 4).entries == ("[unk]",) * 4


def _w(word: str, start: float, end: float, conf: float) -> dict[str, object]:
    return {"word": word, "start": start, "end": end, "conf": conf}


def _judge(phrases: list[str], words: list[dict[str, object]], heard_until: float = 9.0, tail_check: bool = True) -> CommandResult | None:
    vocabulary = {w for p in phrases for w in normalize(p).split()}
    grammar = V.build_grammar(phrases, [], _known(vocabulary), 4)
    result, _ = V.judge(grammar.phrases, words, start=1000, heard_until=1000 + int(heard_until * A.SR), guard=V.Guard(), tail_check=tail_check)
    return result


@pytest.mark.parametrize(
    ("phrase", "confs", "accepted"),
    [
        ("стоп", [0.95], True),
        ("стоп", [0.94], False),
        ("в дом", [0.94, 0.96], True),  # mean 0.95: strict, fewer than five letters
        ("в дом", [0.9, 0.96], False),
        ("ещё раз", [0.8, 0.8], True),
        ("ещё раз", [0.9, 0.68], False),  # mean 0.79
        ("проверка звука", [1.0, 0.6], True),  # mean 0.8
    ],
)
def test_guard_confidence(phrase: str, confs: list[float], accepted: bool) -> None:
    words = [_w(w, 1.0 + i, 1.5 + i, c) for i, (w, c) in enumerate(zip(normalize(phrase).split(), confs, strict=True))]
    result = _judge([phrase], words)
    assert (result is not None) is accepted
    if result is not None:
        assert result.phrase == phrase
        assert result.confidence == pytest.approx(sum(confs) / len(confs), abs=1e-4)
        assert result.end == 1000 + int(round(words[-1]["end"] * A.SR))  # type: ignore[operator]


def test_whole_phrase_only() -> None:
    phrases = ["проверка звука", "стоп"]
    assert _judge(phrases, [_w("проверка", 1, 1.5, 1.0)]) is None
    assert _judge(phrases, [_w("звука", 1, 1.5, 1.0), _w("проверка", 1.6, 2, 1.0)]) is None
    assert _judge(phrases, [_w("проверка", 1, 1.5, 1.0), _w("там", 1.6, 2, 1.0), _w("звука", 2.1, 2.5, 1.0)]) is None
    around = [_w("[unk]", 0.2, 0.5, 1.0), _w("там", 0.6, 0.8, 1.0), _w("проверка", 1, 1.5, 1.0), _w("звука", 1.6, 2, 1.0), _w("[unk]", 2.1, 3, 1.0)]
    result = _judge(phrases, around)
    assert result is not None and result.phrase == "проверка звука"
    assert result.heard == "[unk] там проверка звука [unk]"


def test_longest_then_earliest_phrase_wins() -> None:
    phrases = ["стоп", "проверка звука"]
    words = [_w("стоп", 0.5, 0.9, 1.0), _w("проверка", 1, 1.5, 1.0), _w("звука", 1.6, 2, 1.0)]
    result = _judge(phrases, words)
    assert result is not None and result.phrase == "проверка звука"


def test_last_word_must_have_ended() -> None:
    words = [_w("ещё", 1, 1.5, 1.0), _w("раз", 1.6, 2.0, 1.0)]
    assert _judge(["ещё раз"], words, heard_until=2.02) is None  # may still sound
    assert _judge(["ещё раз"], words, heard_until=2.1) is not None
    assert _judge(["ещё раз"], [*words, _w("[unk]", 2.0, 2.02, 1.0)], heard_until=2.02) is not None  # words follow
    assert _judge(["ещё раз"], words, heard_until=2.02, tail_check=False) is not None  # an endpoint


# --- vosk -----------------------------------------------------------------------------------------


def test_vosk_descriptor() -> None:
    d = V.DESCRIPTOR
    assert (d.id, d.kind, d.api) == ("vosk", "command_recognizer", API_VERSIONS["command_recognizer"])
    assert d.requires_components == ("command_recognizer",)
    values, errors = validate_provider_settings(d, {})
    assert errors == []
    assert values == {"unk_copies": 4, "confidence": {"single_word": 0.95, "other": 0.8}, "stable_s": 0.48, "min_tail_s": 0.04}
    assert all(s.advanced for s in d.settings)


def test_vosk_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ProviderError) as info:
        V.create({}, tmp_path)
    assert info.value.code == "no_model"


def test_vosk_leaves_out_phrases_with_unknown_words(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    vosk_recognizer.set_phrases(["спряжение глагола", "формы глагола", "Ещё раз"], TRAPS)
    assert [p.original for p in vosk_recognizer.phrases] == ["формы глагола", "Ещё раз"]
    assert vosk_recognizer.unknown_words(["спряжение", "глагола", "ещё", "еще"]) == ["спряжение", "еще"]


def _builtin_audio(speaker: A.Speaker, phrase: str, scale: float) -> np.ndarray:
    """Piper garbles single short words said alone, so those come after «ну», a trap word."""
    text = phrase if len(phrase.split()) > 1 else f"Ну, {phrase}."
    return A.join(A.silence(0.4), speaker.say(text, scale), A.silence(1.2))


def test_vosk_live_builtin_phrases(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    """All Russian built-in phrases by two Piper voices at three speeds, with the shipped trap words."""
    speakers = A.need_speakers()
    vosk_recognizer.set_phrases(BUILTIN, TRAPS)
    total = correct = in_feed = 0
    lags = []
    for speaker in speakers:
        for scale in (0.9, 1.0, 1.2):
            for phrase in BUILTIN:
                audio = _builtin_audio(speaker, phrase, scale)
                result, how, fed = listen(vosk_recognizer, audio)
                total += 1
                if result is not None and result.phrase == phrase:
                    correct += 1
                    in_feed += how == "feed"
                    lags.append((START + fed - (result.end or 0)) / A.SR)
    print(
        f"\nvosk built-in ru phrases (Piper): {correct}/{total} correct, {in_feed} decided while listening; "
        f"decision {np.median(lags):.2f} s after the last word (median), {max(lags):.2f} s at most"
    )
    assert correct >= 0.9 * total


def test_vosk_live_testdata_commands(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    """The prototype's command pieces (Windows voices) with its phrase list."""
    root = A.need_audio()
    phrases = ["перевод итальянского", "переведи итальянский", "перевод на итальянский", "формы глагола", "спряжение глагола"]
    vosk_recognizer.set_phrases(phrases, TRAPS)
    usable = {p.original for p in vosk_recognizer.phrases}
    chosen = [p for p in A.pieces(root) if p.plain in usable]
    correct = 0
    for piece in chosen:
        result, _, _ = listen(vosk_recognizer, A.join(A.silence(0.4), A.read_wav(piece.path), A.silence(1.2)))
        correct += result is not None and result.phrase == piece.plain
    print(f"\nvosk testdata command pieces: {correct}/{len(chosen)} correct")
    assert chosen and correct >= 0.9 * len(chosen)


def test_vosk_live_rejects_other_speech(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    """Russian sentences and Italian speech without a built-in phrase, built-in grammar (CMD-24 aims at 6 %)."""
    root = A.need_audio()
    vosk_recognizer.set_phrases(BUILTIN, TRAPS)
    others = [p for p in A.pieces(root) if p.wake_stress is None]
    accepted = 0
    italian = 0
    for piece in others:
        result, _, _ = listen(vosk_recognizer, A.join(A.silence(0.4), A.read_wav(piece.path), A.silence(1.2)))
        if result is not None and result.phrase is not None:
            accepted += 1
            italian += piece.italian
    print(f"\nvosk other speech: {accepted}/{len(others)} accepted ({italian} of them Italian)")
    assert accepted <= 0.1 * len(others)


def test_vosk_live_guard_thresholds(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    """The same audio passes with the CMD-24 defaults and fails with confidence above 1."""
    speaker = A.need_speakers()[0]
    audio = _builtin_audio(speaker, "проверка звука", 1.0)
    vosk_recognizer.set_phrases(BUILTIN, TRAPS)
    result, _, _ = listen(vosk_recognizer, audio)
    assert result is not None and result.phrase == "проверка звука" and result.confidence >= 0.8
    saved = vosk_recognizer.guard
    try:
        vosk_recognizer.guard = V.Guard(single_word=1.01, other=1.01)
        result, how, _ = listen(vosk_recognizer, audio)
        assert how == "finish" and result is not None and result.phrase is None
        assert "проверка звука" in result.heard
    finally:
        vosk_recognizer.guard = saved


def test_vosk_live_boundary_with_data_in_one_breath(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    """Phrase and data without a pause: the decision ends at the phrase's last word, not in the data."""
    speaker = A.need_speakers()[0]
    phrase = speaker.say("ещё раз")
    data = speaker.say("завтра обещают сильный ветер")
    audio = A.join(A.silence(0.4), phrase, data, A.silence(1.2))
    vosk_recognizer.set_phrases(BUILTIN, TRAPS)
    result, _, _ = listen(vosk_recognizer, audio)
    assert result is not None and result.phrase == "ещё раз" and result.end is not None
    phrase_end = START + int(0.4 * A.SR) + phrase.size
    print(f"\nvosk boundary: end of «ещё раз» found {(result.end - phrase_end) / A.SR:+.3f} s from the synthesised end")
    assert abs(result.end - phrase_end) < 0.25 * A.SR


def test_vosk_live_finish_after_a_decision_repeats_it(vosk_recognizer: V.VoskCommandRecognizer) -> None:
    speaker = A.need_speakers()[0]
    vosk_recognizer.set_phrases(BUILTIN, TRAPS)
    result, how, _ = listen(vosk_recognizer, _builtin_audio(speaker, "объясни подробнее", 1.0))
    assert how == "feed" and result is not None
    assert vosk_recognizer.feed(A.silence(0.1)) is None
    assert vosk_recognizer.finish() == result
    assert vosk_recognizer.finish() is None
