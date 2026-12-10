# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shipped localisation files: interface, responses, built-in command sets (D7, LNG-8, LNG-12, RSP-1)."""

import json
import typing
from pathlib import Path

import pytest

from tamakamo.contracts.common import ResponseCode
from tamakamo.core.files import load_yaml_file
from tamakamo.core.locale import Locales
from tamakamo.core.responses import ResponseFiles
from tamakamo.core.template import Template

ROOT = Path(__file__).resolve().parents[1]
INTERFACE_LANGUAGES = ("en", "ru")
SET_LANGUAGES = ("en", "ru")  # de, it, es, fr follow at stage 4
BUILTIN_IDS = {"echo", "question", "repeat", "explain", "stop"}


def strings(language: str) -> dict[str, str]:
    return json.loads((ROOT / "locales" / f"{language}.json").read_text(encoding="utf-8"))["strings"]


def test_interface_files_load_and_english_is_complete() -> None:
    locales = Locales(ROOT / "locales")
    assert locales.load() == []
    english = set(strings("en"))
    for language in INTERFACE_LANGUAGES:
        extra = set(strings(language)) - english
        assert not extra, f"{language}.json has keys missing from en.json: {sorted(extra)}"
    assert locales.missing("ru") == [], "ru.json is incomplete"


@pytest.mark.parametrize("language", INTERFACE_LANGUAGES[1:])
def test_translations_keep_the_placeholders(language: str) -> None:
    en = strings("en")
    for key, text in strings(language).items():
        assert Template(text).names == Template(en[key]).names, key


def test_every_response_code_has_an_explanation_and_a_title_exists_for_builtins() -> None:
    en = strings("en")
    for code in typing.get_args(ResponseCode):
        assert f"response.code.{code}" in en
    for command in BUILTIN_IDS:
        assert f"command.title.{command}" in en


@pytest.mark.parametrize("language", SET_LANGUAGES)
def test_response_sets_cover_every_code(language: str) -> None:
    files = ResponseFiles(ROOT / "responses", None)
    assert files.load() == []
    for code in typing.get_args(ResponseCode):
        assert files.text(code, language), f"{language}: {code}"
    assert files.mode("stopped", language) == "cue"


@pytest.mark.parametrize("language", SET_LANGUAGES)
def test_builtin_sets_follow_the_rules(language: str) -> None:
    data = load_yaml_file(ROOT / "builtin" / f"{language}.yaml").data
    assert data["version"] == 1 and data["language"] == language
    commands = data["commands"]
    assert set(commands) == BUILTIN_IDS
    phrase_words = {word for c in commands.values() for phrase in c["phrases"] for word in phrase.split()}
    assert all(c["phrases"] for c in commands.values())
    overlap = phrase_words & set(data["trap_words"])
    assert not overlap, f"trap words that are phrase words: {sorted(overlap)}"
    assert len(data["trap_words"]) >= 50 and len(set(data["trap_words"])) == len(data["trap_words"])
    reserved = commands["stop"]["reserved"]
    for name, command in commands.items():
        if name != "stop":
            assert not phrase_words_of(command) & set(reserved), name
    Template(data["prompts"]["explain"], allowed={"answer_language"})
    Template(data["prompts"]["explain_with_data"], allowed={"answer_language", "data"})
    translate = data["translate"]
    names = {f"from_{f}" for f in translate["forms"]} | {f"to_{f}" for f in translate["forms"]}
    for template in translate["from"] + translate["to"]:
        Template(template, allowed=names)
    for forms in translate["languages"].values():
        assert set(forms) == set(translate["forms"])


def phrase_words_of(command: dict) -> set[str]:
    return {word for phrase in command["phrases"] for word in phrase.split()}


def test_russian_set_keeps_yo() -> None:
    """LNG-8: the vocabulary spells «ещё» with «ё»; the shipped phrase must too."""
    data = load_yaml_file(ROOT / "builtin" / "ru.yaml").data
    assert "ещё раз" in data["commands"]["repeat"]["phrases"]
