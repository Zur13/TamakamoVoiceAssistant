# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Language names and scripts shipped with the app (architecture 5.4 rule 5, LNG-13)."""

import json

import pytest

from tamakamo.core import languages as L

# Languages the v1 engines offer: Piper voices and Vosk models (catalog languages), plus the six
# command languages of A5.
ENGINE_LANGUAGES = (
    "ar ca cs cy da de el en es fa fi fr hi hu id is it ka kk ko lb lv ml ne nl no pl pt ro ru sk sl sr sv "
    "sw te tr uk vi zh ja eo tl uz ky br gu tg be bg hr he et lt mk ms ta th ur"
).split()


def test_data_file_is_consistent() -> None:
    raw = json.loads(L.DATA_FILE.read_text(encoding="utf-8"))
    for code, entry in raw["languages"].items():
        assert code == code.lower() and 2 <= len(code) <= 3, code
        assert entry["name"] and entry["script"] in raw["scripts"], code
    for names in raw["scripts"].values():
        assert names and all(n == n.lower() for n in names)


@pytest.mark.parametrize("code", ENGINE_LANGUAGES)
def test_engine_languages_have_a_name_and_a_script(code: str) -> None:
    assert L.english_name(code) != code
    assert L.language_scripts(code)


def test_cldr_likely_scripts() -> None:
    assert L.language_scripts("ru") == {"cyrillic"}
    for code in ("en", "de", "it", "es", "fr"):
        assert L.language_scripts(code) == {"latin"}
    assert L.language_scripts("sr") == {"cyrillic"}  # CLDR: sr -> sr_Cyrl_RS
    assert L.language_scripts("el") == {"greek"}


def test_multi_script_codes_are_expanded() -> None:
    assert L.language_scripts("zh") == {"han"}  # Hans
    assert L.language_scripts("yue") == {"han"}  # Hant
    assert L.language_scripts("ja") == {"han", "hiragana", "katakana"}  # Jpan
    assert L.language_scripts("ko") == {"hangul", "han"}  # Kore


def test_tags_with_region_or_script() -> None:
    assert L.primary_subtag("en-US") == "en" and L.primary_subtag("pt_BR") == "pt"
    assert L.english_name("en-US") == "English"
    assert L.language_scripts("zh-Hant") == {"han"}
    assert L.language_scripts("sr-Latn") == {"latin"}  # an explicit script subtag wins
    assert L.likely_script("uz") == "Latn"


def test_unknown_language() -> None:
    assert L.english_name("xx") == "xx"
    assert L.language_scripts("xx") == frozenset()
    assert L.likely_script("xx") is None


def test_english_names() -> None:
    assert [L.english_name(c) for c in ("ru", "en", "it", "de", "es", "fr")] == [
        "Russian", "English", "Italian", "German", "Spanish", "French",
    ]  # fmt: skip
    assert "ru" in L.known_languages()


@pytest.mark.parametrize(
    ("ch", "script"),
    [
        ("a", "latin"), ("Z", "latin"), ("é", "latin"), ("ß", "latin"), ("Æ", "latin"), ("ı", "latin"),
        ("Ａ", "latin"),  # fullwidth
        ("ж", "cyrillic"), ("Ё", "cyrillic"), ("ї", "cyrillic"), ("ә", "cyrillic"),
        ("α", "greek"), ("א", "hebrew"), ("ب", "arabic"), ("क", "devanagari"), ("ა", "georgian"),
        ("中", "han"), ("々", "han"), ("あ", "hiragana"), ("ア", "katakana"), ("ﾊ", "katakana"),
        ("한", "hangul"), ("ก", "thai"),
    ],
)  # fmt: skip
def test_letter_script(ch: str, script: str) -> None:
    assert L.letter_script(ch) == script
    assert script in L.known_scripts() or script in (L.LATIN, L.CYRILLIC)


@pytest.mark.parametrize("ch", ["1", " ", "-", ".", "«", "\n", "€", "́"])
def test_non_letters_have_no_script(ch: str) -> None:
    assert L.letter_script(ch) is None


def test_word_marks_continue_words() -> None:
    assert L.is_word_mark("́")  # combining acute accent
    assert L.is_word_mark("ー")  # katakana-hiragana prolonged sound mark
    assert L.is_word_mark("ʼ")  # modifier letter apostrophe
    assert not L.is_word_mark("a") and not L.is_word_mark("-") and not L.is_word_mark("1")
