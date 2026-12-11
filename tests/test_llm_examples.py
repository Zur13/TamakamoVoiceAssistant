# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Examples of part (c) of the service prompt (LLM-14, LNG-7): built for any profile, themselves lossless."""

import itertools
import re

import pytest

from tamakamo.contracts.llm import LlmRequest
from tamakamo.llm import PromptBuilder, TagParser
from tamakamo.llm.examples import build
from tamakamo.llm.prompt import MAX_PROMPT_TOKENS, prompt_token_bound

V1 = ("en", "ru", "de", "it", "es", "fr")
TAGGED = re.compile(r"Example reply: (.*)$", re.MULTILINE)


@pytest.mark.parametrize(("answer", "other1", "other2"), list(itertools.permutations(V1, 3)))
def test_every_example_is_lossless_for_every_profile(answer: str, other1: str, other2: str) -> None:
    profile = (answer, other1, other2)
    inline, dialogues = build(answer, profile)
    assert inline.startswith(", like this: <") and "{" not in inline + dialogues
    tagged = [inline.removeprefix(", like this: "), *TAGGED.findall(dialogues)]
    assert len(tagged) == 4  # the inline example and three dialogues
    for text in tagged:
        parser = TagParser(profile, answer)
        parser.parse(text)
        assert not parser.violations, (profile, text, dict(parser.violations))


def test_examples_follow_the_profile_order() -> None:
    inline, dialogues = build("ru", ("ru", "it", "en"))
    assert "<it>grazie</it>" in inline
    assert "<it>Dov'è la stazione?</it>" in dialogues and "<en>Where is the station?</en>" in dialogues
    assert "по-итальянски" in dialogues


def test_smaller_profiles_drop_what_they_cannot_show() -> None:
    inline, dialogues = build("en", ("en", "it"))
    assert "<it>grazie</it>" in inline
    assert "station" not in dialogues  # the mixed dialogue needs two other languages
    assert "<it>La capitale della Spagna è Madrid.</it>" in dialogues
    inline, dialogues = build("en", ("en",))
    assert inline == "." and "Colosseum" in dialogues and "Madrid" not in dialogues


def test_a_language_without_data_gets_the_rules_alone() -> None:
    text = PromptBuilder().build(LlmRequest("x", "", "uk", ("uk", "en"), {}, {}, (), None, "llm.answer"), True)
    assert "even a single word inside a sentence.\nAlways begin the reply with a tag" in text
    assert "Example" not in text


def test_examples_are_marked_as_not_part_of_the_conversation() -> None:
    """A model took "User:"/"Assistant:" example lines for earlier turns and explained "where is the
    station" instead of the real previous answer (2026-12-11)."""
    _, dialogues = build("ru", ("ru", "it", "en"))
    assert "not part of this conversation" in dialogues and "Example request: " in dialogues
    assert "User:" not in dialogues and "Assistant:" not in dialogues


@pytest.mark.parametrize("answer", V1)
def test_every_v1_answer_language_fits_the_limit(answer: str) -> None:
    profile = (answer, *[code for code in V1 if code != answer])
    for action in ("llm.answer", "llm.explain", "llm.translate"):
        text = PromptBuilder().build(LlmRequest("x", "", answer, profile, {}, {}, (), None, action), True)
        assert prompt_token_bound(text) <= MAX_PROMPT_TOKENS, (answer, action, len(text))
