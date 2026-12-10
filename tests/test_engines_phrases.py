# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Phrase normalisation and the ``PhraseChecker`` contract suite (CMD-3, CMD-24, LNG-8, ARC-15).

The checker runs over the fake command recogniser always and over Vosk when ``TAMAKAMO_TEST_MODELS``
holds ``vosk-small-ru``.
"""

from collections.abc import Callable, Iterator

import pytest
from engines.audio import need_model
from engines.fakes import FakeCommandRecognizer

from tamakamo.contracts.input import CommandRecognizer, PhraseChecker, PhraseIssue
from tamakamo.input.phrases import VocabularyPhraseChecker, is_single_word, normalize, words

# --- normalize ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ещё раз", "ещё раз"),  # «ё» kept (the prototype turned it into «е»)
        ("ЕЩЁ  РАЗ!", "ещё раз"),
        ("ёж", "ёж"),  # decomposed ё composes
        ("Эй, Тама́камо!", "эй тамакамо"),  # stress mark over a Cyrillic vowel dropped
        ("Тамака́мо", "тамакамо"),
        ("  проверка,   звука. ", "проверка звука"),
        ("что-нибудь", "что-нибудь"),  # in the Russian vocabulary with the hyphen
        ("don’t stop", "don't stop"),
        ("-стоп-", "стоп"),
        ("Straße", "straße"),  # lower(), not casefold(): ß stays as vocabularies spell it
        ("Café crème", "café crème"),
        ("Перевод (на) итальянский", "перевод на итальянский"),
        ("", ""),
        ("?!", ""),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


@pytest.mark.parametrize("text", ["Ещё раз", "Эй, Тама́камо!", "don’t", "Straße — café", "ё"])
def test_normalize_is_idempotent(text: str) -> None:
    assert normalize(normalize(text)) == normalize(text)


def test_words() -> None:
    assert words("Ещё, раз!") == ["ещё", "раз"]


@pytest.mark.parametrize(
    ("phrase", "single"),
    [("стоп", True), ("эхо", True), ("в дом", True), ("ещё раз", False), ("проверка звука", False), ("stop all", False)],
)
def test_single_word_phrases(phrase: str, single: bool) -> None:
    """One word, or fewer than five letters (CMD-3): the strict guard of CMD-24 applies."""
    assert is_single_word(phrase) is single


# --- PhraseChecker contract suite -----------------------------------------------------------------

KNOWN = {"ещё", "раз", "проверка", "звука", "стоп", "эхо", "повтори"}
MADE_UP = "бзыщмяк"


def _fake() -> CommandRecognizer:
    return FakeCommandRecognizer(KNOWN)


def _vosk() -> CommandRecognizer:
    from tamakamo.input.providers.vosk import create

    return create({}, need_model("vosk-small-ru"))


RECOGNIZERS: dict[str, Callable[[], CommandRecognizer]] = {"fake": _fake, "vosk": _vosk}


@pytest.fixture(scope="module", params=sorted(RECOGNIZERS))
def recognizer(request: pytest.FixtureRequest) -> Iterator[CommandRecognizer]:
    yield RECOGNIZERS[request.param]()


@pytest.fixture
def checker(recognizer: CommandRecognizer) -> PhraseChecker:
    return VocabularyPhraseChecker({"ru": recognizer})


def test_checker_flags_a_made_up_word_and_keeps_yo(checker: PhraseChecker) -> None:
    issues = checker.check("ru", ["ещё раз", f"проверка {MADE_UP}", "Ещё раз!", "стоп"])
    assert issues == [PhraseIssue(f"проверка {MADE_UP}", (MADE_UP,))]


def test_checker_names_each_unknown_word_once(checker: PhraseChecker) -> None:
    issues = checker.check("ru", [f"{MADE_UP} {MADE_UP} ыыщщ"])
    assert len(issues) == 1
    assert issues[0].unknown_words == (MADE_UP, "ыыщщ")


def test_checker_with_no_phrases(checker: PhraseChecker) -> None:
    assert checker.check("ru", []) == []
    assert checker.check("ru", ["", "?!"]) == []


def test_recognizer_unknown_words_keeps_yo(recognizer: CommandRecognizer) -> None:
    assert recognizer.unknown_words(["ещё", "Ещё", "раз", MADE_UP]) == [MADE_UP]


# --- checker without a recogniser and with a failing one ------------------------------------------


def test_checker_without_recogniser_returns_nothing() -> None:
    checker = VocabularyPhraseChecker(lambda language: None)
    assert checker.check("de", ["guten tag"]) == []


def test_checker_never_raises() -> None:
    class Broken(FakeCommandRecognizer):
        def unknown_words(self, words: list[str]) -> list[str]:
            raise RuntimeError("boom")

    def lookup(language: str) -> CommandRecognizer | None:
        if language == "xx":
            raise KeyError(language)
        return Broken(KNOWN)

    checker = VocabularyPhraseChecker(lookup)
    assert checker.check("ru", ["ещё раз"]) == []
    assert checker.check("xx", ["ещё раз"]) == []


def test_checker_chooses_the_language() -> None:
    checker = VocabularyPhraseChecker({"ru": FakeCommandRecognizer(KNOWN), "en": FakeCommandRecognizer({"stop"})})
    assert checker.check("en", ["stop", "ещё"]) == [PhraseIssue("ещё", ("ещё",))]
    assert checker.check("ru", ["stop", "ещё"]) == [PhraseIssue("stop", ("stop",))]


def test_vosk_vocabulary_spells_yo() -> None:
    """The Russian vocabulary has «ещё» but not «еще»: a check that dropped «ё» would refuse «ещё раз»."""
    recognizer = _vosk()
    assert recognizer.unknown_words(["ещё", "еще", "что-нибудь"]) == ["еще"]
