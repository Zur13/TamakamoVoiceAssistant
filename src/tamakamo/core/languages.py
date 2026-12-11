# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Language facts shipped with the app: English names and scripts (architecture 5.4 rule 5, LNG-13).

``language_data.json`` next to this file holds, per language key, the English name (used where a
prompt names a language, for example ``{answer_language}``) and the CLDR likely script
(likelySubtags: ``ru`` -> ``ru_Cyrl_RU``). A script code that stands for several scripts is expanded
(``Hans``, ``Hant`` -> Han; ``Jpan`` -> Han, Hiragana, Katakana; ``Kore`` -> Hangul, Han), so a
language added through the catalog needs no code change.

Scripts are named by lowercase Unicode script names (``latin``, ``cyrillic``, ``han`` ...), the same
names the settings use for per-script voices (``languages.script_voices``). The standard library has no
Unicode script property, so ``letter_script`` derives the script from the character name; that is
exact for the scripts v1 offers (Latin, Cyrillic) and good enough for the others.
"""

import json
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

LATIN = "latin"
CYRILLIC = "cyrillic"

DATA_FILE = Path(__file__).with_name("language_data.json")


@dataclass(frozen=True, slots=True)
class LanguageData:
    names: Mapping[str, str]
    likely_scripts: Mapping[str, str]  # language key -> ISO 15924 code
    script_sets: Mapping[str, tuple[str, ...]]  # ISO 15924 code -> script names


@cache
def _data() -> LanguageData:
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    names = {code: entry["name"] for code, entry in raw["languages"].items()}
    likely = {code: entry["script"] for code, entry in raw["languages"].items()}
    sets = {code: tuple(scripts) for code, scripts in raw["scripts"].items()}
    return LanguageData(names, likely, sets)


def primary_subtag(code: str) -> str:
    """The app's language key of a BCP 47 tag: ``en-US`` -> ``en``."""
    return code.replace("_", "-").split("-", 1)[0].strip().lower()


def english_name(code: str) -> str:
    """English name of a language key (``ru`` -> ``Russian``); the key itself when unknown."""
    return _data().names.get(primary_subtag(code), code)


def known_languages() -> list[str]:
    """Language keys with a shipped name and script, sorted."""
    return sorted(_data().names)


def likely_script(code: str) -> str | None:
    """ISO 15924 code of a language's script: an explicit script subtag (``zh-Hant``) wins, else the
    CLDR likely script; None when unknown."""
    parts = code.replace("_", "-").split("-")
    for part in parts[1:]:
        if len(part) == 4 and part.isalpha():
            return part.title()
    return _data().likely_scripts.get(primary_subtag(code))


def scripts_of_code(script_code: str) -> frozenset[str]:
    """Script names an ISO 15924 code stands for (``Jpan`` -> han, hiragana, katakana)."""
    data = _data()
    if script_code in data.script_sets:
        return frozenset(data.script_sets[script_code])
    return frozenset()


@lru_cache(maxsize=512)
def language_scripts(code: str) -> frozenset[str]:
    """Script names whose letters a language writes with; empty when the language is unknown."""
    script_code = likely_script(code)
    return scripts_of_code(script_code) if script_code else frozenset()


@cache
def known_scripts() -> frozenset[str]:
    """Every script name the shipped data mentions."""
    return frozenset(name for names in _data().script_sets.values() for name in names)


# Character names whose first word is not the script name.
_NAME_PREFIXES: tuple[tuple[str, str | None], ...] = (
    ("CJK ", "han"),
    ("IDEOGRAPHIC ", "han"),
    ("KATAKANA-HIRAGANA ", None),  # prolonged sound mark and the like: shared by both kana
    ("MODIFIER LETTER ", None),
)
_WIDTH_PREFIXES = ("FULLWIDTH ", "HALFWIDTH ")


@lru_cache(maxsize=4096)
def letter_script(ch: str) -> str | None:
    """Script name of a letter (Unicode category L*), for example ``latin`` for "é".

    None for anything that is not a letter, and for letters that belong to no single known script
    (modifier letters, ordinal indicators): callers treat those like combining marks, which continue
    the word they follow.
    """
    if len(ch) != 1 or not unicodedata.category(ch).startswith("L"):
        return None
    name = unicodedata.name(ch, "")
    for prefix in _WIDTH_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    for prefix, script in _NAME_PREFIXES:
        if name.startswith(prefix):
            return script
    first = name.split(" ", 1)[0].lower()
    return first if first in _letter_scripts() else None


@cache
def _letter_scripts() -> frozenset[str]:
    return known_scripts() | {LATIN, CYRILLIC, "coptic", "cherokee", "tifinagh", "bopomofo", "syriac", "nko"}


def is_word_mark(ch: str) -> bool:
    """A combining mark (category M*), or a letter of no single script: it continues a word."""
    if len(ch) != 1:
        return False
    category = unicodedata.category(ch)
    return category.startswith("M") or (category.startswith("L") and letter_script(ch) is None)


def voices_to_assign(components: Iterable[Any], output: Sequence[str], voices: Mapping[str, Any]) -> dict[str, str]:
    """LNG-6: each output language without a chosen voice, with the first installed voice for it in
    catalog order (``ComponentInfo`` items); a language without an installed voice is left out (it is
    then a missing component, LNG-4)."""
    infos = list(components)
    out: dict[str, str] = {}
    for language in output:
        if voices.get(language):
            continue
        found = next((c.id for c in infos if c.kind == "voice" and c.state == "installed" and language in c.languages), None)
        if found is not None:
            out[language] = found
    return out

