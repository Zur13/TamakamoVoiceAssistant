# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one normal form of command phrases (CMD-3, CMD-24, LNG-8), shared by ``input`` (grammar, mapping a
recognised phrase back to its command) and ``commands`` (the phrase rules of the Commands page).

It keeps the letter «ё», because recogniser vocabularies spell words like «ещё» with it (the prototype
replaced it with «е», which made such words unknown).
"""

import unicodedata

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
