# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""V7: every word of the shipped built-in phrases, reserved "stop" words, translate templates (with every
language-name form) and trap words is in the vocabulary of the language's command model (LNG-8, CMD-3,
CMD-24).

A language runs when ``TAMAKAMO_TEST_MODELS`` holds its Vosk model as ``vosk-small-<lang>*`` or
``vosk-model-small-<lang>*``; otherwise it is skipped.
"""

from pathlib import Path
from typing import Any

import pytest
from engines.audio import models_dir

from tamakamo.core.files import load_yaml_file

ROOT = Path(__file__).resolve().parents[1]
SET_LANGUAGES = ("en", "ru", "de", "it", "es", "fr")


def model_for(language: str) -> Path:
    root = models_dir()
    if root is None:
        pytest.skip("TAMAKAMO_TEST_MODELS is not set")
    for pattern in (f"vosk-small-{language}*", f"vosk-model-small-{language}*"):
        found = sorted(p for p in root.glob(pattern) if p.is_dir())
        if found:
            return found[0]
    pytest.skip(f"no Vosk model for {language} under TAMAKAMO_TEST_MODELS")


def shipped_texts(data: dict[str, Any]) -> dict[str, list[str]]:
    """Every text of a built-in set the command recogniser must know, by kind."""
    commands = data["commands"]
    translate = data.get("translate") or {}
    templates = []
    for forms in (translate.get("languages") or {}).values():
        for prefix in ("from", "to"):
            for template in translate.get(prefix) or []:
                text = str(template)
                for form, word in forms.items():
                    text = text.replace("{" + prefix + "_" + form + "}", str(word))
                templates.append(text)
    return {
        "phrases": [p for c in commands.values() for p in c["phrases"]],
        "reserved": list(commands["stop"].get("reserved") or []),
        "templates": templates,
        "trap_words": list(data.get("trap_words") or []),
    }


def test_the_texts_of_a_set_are_collected() -> None:
    texts = shipped_texts(load_yaml_file(ROOT / "builtin" / "ru.yaml").data)
    assert "ещё раз" in texts["phrases"] and "стойте" in texts["reserved"]
    assert "перевод итальянского" in texts["templates"] and "перевод на немецкий" in texts["templates"]


@pytest.mark.parametrize("language", SET_LANGUAGES)
def test_the_built_in_set_is_in_the_vocabulary(language: str) -> None:
    from tamakamo.input.providers.vosk import create

    model = model_for(language)
    path = ROOT / "builtin" / f"{language}.yaml"
    assert path.exists(), f"no built-in set for {language}"
    texts = shipped_texts(load_yaml_file(path).data)
    recognizer = create({}, model)
    try:
        unknown = {}
        for kind, items in texts.items():
            missing = {text: recognizer.unknown_words(text.split()) for text in items}
            missing = {text: words for text, words in missing.items() if words}
            if missing:
                unknown[kind] = missing
    finally:
        getattr(recognizer, "close", lambda: None)()
    assert not unknown, f"{language}: words outside the vocabulary: {unknown}"
