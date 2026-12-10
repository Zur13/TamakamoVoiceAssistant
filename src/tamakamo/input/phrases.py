# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Phrase normalisation and the vocabulary check of command phrases (CMD-3, CMD-24, LNG-8).

``normalize`` is the one normal form of command phrases in ``input``: the command recogniser builds its
grammar from it and the pipeline maps a recognised phrase back to its command with it. It keeps the
letter «ё», because recogniser vocabularies spell words like «ещё» with it (the prototype replaced it
with «е», which made such words unknown).
"""

import logging
import unicodedata
from collections.abc import Callable, Mapping

from tamakamo.contracts.input import CommandRecognizer, PhraseIssue

log = logging.getLogger(__name__)

_STRESS_MARKS = frozenset("̀́")  # grave and acute written over Cyrillic vowels as stress marks
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "‐": "-", "‑": "-"})
_JOINERS = "'-"  # kept inside a word: "don't", «что-нибудь»; vocabularies spell such words joined
SINGLE_WORD_LETTERS = 5
"""A phrase with fewer letters than this counts as a single-word phrase (CMD-3, CMD-24)."""


def _is_cyrillic(c: str) -> bool:
    return "Ѐ" <= c <= "ӿ"


def normalize(text: str) -> str:
    """Lower case, punctuation to spaces, single spaces; «ё» kept, stress marks over Cyrillic dropped.

    Letters keep their diacritics (é, ü, ß, ё, й); an apostrophe or hyphen inside a word stays. The result
    is idempotent: ``normalize(normalize(s)) == normalize(s)``.
    """
    decomposed = unicodedata.normalize("NFD", text.translate(_APOSTROPHES))
    kept: list[str] = []
    base = ""
    for c in decomposed:
        if unicodedata.combining(c):
            if c in _STRESS_MARKS and _is_cyrillic(base):
                continue
            kept.append(c)
            continue
        base = c
        kept.append(c)
    composed = unicodedata.normalize("NFC", "".join(kept)).lower()
    chars = [c if c.isalnum() or unicodedata.combining(c) or c in _JOINERS else " " for c in composed]
    words = (w.strip(_JOINERS) for w in "".join(chars).split())
    return " ".join(w for w in words if w)


def words(text: str) -> list[str]:
    """The words of ``normalize(text)``."""
    return normalize(text).split()


def is_single_word(phrase: str) -> bool:
    """One word, or fewer than five letters in all (CMD-3); such phrases get the strict guard (CMD-24)."""
    parts = words(phrase)
    letters = sum(1 for w in parts for c in w if c.isalpha())
    return len(parts) <= 1 or letters < SINGLE_WORD_LETTERS


RecognizerLookup = Callable[[str], CommandRecognizer | None]


class VocabularyPhraseChecker:
    """``PhraseChecker`` over ``CommandRecognizer.unknown_words`` of the command language's recogniser.

    ``recognizers`` maps a command language to its recogniser, or is a function giving it (``None``: no
    recogniser for that language). Without a recogniser, or if the recogniser fails, nothing can be
    checked: ``check`` returns no issues and logs the reason code. Thread-safe as the recognisers are.
    """

    def __init__(self, recognizers: Mapping[str, CommandRecognizer] | RecognizerLookup) -> None:
        if callable(recognizers):
            self._lookup: RecognizerLookup = recognizers
        else:
            table = dict(recognizers)
            self._lookup = table.get

    def check(self, language: str, phrases: list[str]) -> list[PhraseIssue]:
        try:
            recognizer = self._lookup(language)
        except Exception as exc:  # noqa: BLE001 - port boundary: never raise to the caller
            log.warning("phrase check skipped: lookup_failed (%s)", type(exc).__name__)
            return []
        if recognizer is None:
            log.warning("phrase check skipped: no_recognizer for %s", language)
            return []
        per_phrase = [(phrase, words(phrase)) for phrase in phrases]
        vocabulary = sorted({w for _, ws in per_phrase for w in ws})
        if not vocabulary:
            return []
        try:
            unknown = {normalize(w) for w in recognizer.unknown_words(vocabulary)}
        except Exception as exc:  # noqa: BLE001 - port boundary; the message may hold phrase words (SEC-3)
            log.warning("phrase check skipped: recognizer_failed (%s)", type(exc).__name__)
            return []
        issues: list[PhraseIssue] = []
        for phrase, ws in per_phrase:
            missing = tuple(dict.fromkeys(w for w in ws if w in unknown))
            if missing:
                issues.append(PhraseIssue(phrase, missing))
        log.info("phrase check: %d phrases, %d with unknown words", len(phrases), len(issues))
        return issues
