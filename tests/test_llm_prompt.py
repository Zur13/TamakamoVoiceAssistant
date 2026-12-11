# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``PromptBuilder`` and the request text (LLM-14, D21, architecture 5.4 and 6.9)."""

from dataclasses import replace

import pytest

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmRequest
from tamakamo.llm.prompt import (
    ENVIRONMENT,
    LANGUAGES,
    MAX_PROMPT_TOKENS,
    RECOGNITION_HINT,
    STYLE,
    PromptBuilder,
    PromptError,
    answer_text,
    estimate_tokens,
    prompt_token_bound,
    exchange_text,
    final_message,
    format_input,
)

ACTION_TYPES = ("llm.answer", "llm.explain", "llm.translate")
SIX = ("en", "ru", "de", "it", "es", "fr")


def request(**kw) -> LlmRequest:
    base = dict(
        user_text="what is the colosseum",
        command_prompt="",
        answer_language="ru",
        allowed_languages=("ru", "en", "it"),
        command_script_voices={},
        global_script_voices={},
    )
    base.update(kw)
    return LlmRequest(**base)  # type: ignore[arg-type]


def entry(answer: tuple[Segment, ...], *, context: bool = True, data: str | None = "tell me about rome",
          title: str = "Question", phrase: str | None = "question", command_id: str = "question") -> HistoryEntry:  # fmt: skip
    return HistoryEntry(
        id="e1", request_id="r1", t="2026-12-07T09:42:30Z", source="voice", command_id=command_id, title=title,
        phrase=phrase, data=RequestData(data, "en") if data is not None else None, answer=Answer(segments=answer),
        status="done", complete=True, context=context,
    )  # fmt: skip


@pytest.fixture(scope="module")
def builder() -> PromptBuilder:
    return PromptBuilder()


# --- the shipped prompt ---------------------------------------------------------------------------


def test_shipped_prompt_is_versioned_with_environment_first(builder: PromptBuilder) -> None:
    assert builder.version >= 1
    assert builder.sections == (ENVIRONMENT, RECOGNITION_HINT, STYLE, LANGUAGES)
    text = builder.build(request(), True)
    assert text.startswith(builder.environment())


@pytest.mark.parametrize("profile", [("ru",), ("ru", "en", "it"), SIX, SIX + ("uk", "pl")])
def test_prompt_stays_within_600_tokens(builder: PromptBuilder, profile: tuple[str, ...]) -> None:
    for action in ACTION_TYPES:
        text = builder.build(request(allowed_languages=profile, answer_language=profile[0], action_type=action), True)
        assert prompt_token_bound(text) <= MAX_PROMPT_TOKENS, (profile, action, len(text))


@pytest.mark.parametrize("action", ACTION_TYPES)
@pytest.mark.parametrize("hint", [True, False])
def test_environment_part_is_in_every_request(builder: PromptBuilder, action: str, hint: bool) -> None:
    assert builder.environment() in builder.build(request(action_type=action), hint)


def test_recognition_hint_only_for_answer_and_explain_while_on(builder: PromptBuilder) -> None:
    hint = builder.section_text(RECOGNITION_HINT)
    assert hint in builder.build(request(action_type="llm.answer"), True)
    assert hint in builder.build(request(action_type="llm.explain"), True)
    assert hint not in builder.build(request(action_type="llm.translate"), True)
    assert hint not in builder.build(request(action_type="llm.answer"), False)
    assert builder.parts("llm.translate", True) == (ENVIRONMENT, STYLE, LANGUAGES)
    assert builder.parts("llm.answer", True) == (ENVIRONMENT, RECOGNITION_HINT, STYLE, LANGUAGES)


def test_languages_part_names_the_answer_language_and_the_tags(builder: PromptBuilder) -> None:
    text = builder.build(request(answer_language="it", allowed_languages=("ru", "en", "it")), True)
    assert "Answer in Italian" in text
    assert "<ru>...</ru> Russian, <en>...</en> English, <it>...</it> Italian" in text
    assert "{" not in text and "}" not in text
    text = builder.build(request(answer_language="ru", allowed_languages=()), True)
    assert "<ru>...</ru> Russian" in text  # without a profile: the answer language alone


def test_style_part(builder: PromptBuilder) -> None:
    assert "one to three sentences" in builder.build(request(), True)


def test_environment_part_says_what_lmc14e_requires(builder: PromptBuilder) -> None:
    env = builder.environment()
    for words in ("voice assistant", "speech recognition", "read", "Markdown", "lists", "tables", "emoji", "URLs",
                  "code", "explicitly asks", "symbols and abbreviations", "tags", "not markup"):  # fmt: skip
        assert words in env, words


def test_display_text_shows_every_section(builder: PromptBuilder) -> None:
    shown = builder.display_text()
    for name in builder.sections:
        assert f"[{name}]" in shown


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[environment]\nx\n[recognition_hint]\nx\n[style]\nx\n[languages]\nx", "version"),
        ("version: 1\n[style]\nx\n[environment]\nx\n[recognition_hint]\nx\n[languages]\nx", "first"),
        ("version: 1\n[environment]\nx\n[style]\nx\n[languages]\nx", "exactly"),
        ("version: 1\n[environment]\nx {oops}\n[recognition_hint]\nx\n[style]\nx\n[languages]\nx", "unknown"),
        ("version: 1\n[environment]\n\n[recognition_hint]\nx\n[style]\nx\n[languages]\nx", "empty"),
        ("version: 1\nstray\n[environment]\nx\n[recognition_hint]\nx\n[style]\nx\n[languages]\nx", "before"),
    ],
)
def test_malformed_prompt_files_are_refused(text: str, message: str) -> None:
    with pytest.raises(PromptError, match=message):
        PromptBuilder(text)


# --- the new request ------------------------------------------------------------------------------


def test_final_message_is_the_filled_prompt_or_the_user_text() -> None:
    assert final_message(request(user_text=" hello ")) == "hello"
    filled = "Translate the following text from Italian into Russian.\n\nbuongiorno"
    assert final_message(request(user_text="buongiorno", command_prompt=filled + "\n")) == filled


def test_final_message_never_parses_the_prompt_again() -> None:
    # commands inserted the user's text once; braces in it stay as they are
    req = request(user_text="say {data} {{x}} {", command_prompt='Q: "say {data} {{x}} {"')
    assert final_message(req) == 'Q: "say {data} {{x}} {"'


def test_empty_message() -> None:
    assert final_message(request(user_text="  ", command_prompt="")) == ""
    assert final_message(request(user_text="", command_prompt="  ")) == ""


# --- history as text ------------------------------------------------------------------------------


def test_llm_exchange_is_previous_question_and_answer() -> None:
    e = entry((Segment("ru", "Колизей — амфитеатр в Риме."),))
    assert exchange_text(e) == "Previous question: tell me about rome\nPrevious answer: Колизей — амфитеатр в Риме."
    no_data = replace(e, data=None)
    assert exchange_text(no_data).startswith("Previous question: question\n")


def test_another_llm_command_is_named_before_its_data() -> None:
    """A translation's data alone read as a question: asked "why so?", the model explained why it had
    answered in Italian instead of explaining the translation (2026-12-11)."""
    translation = entry((Segment("it", "Me ne andrò lontano."),), data="Я уеду далеко.", title="переведи на итальянский",
                        command_id="translate_ru_it")  # fmt: skip
    assert exchange_text(translation) == ("Previous request: переведи на итальянский: Я уеду далеко.\n"
                                          "Previous answer: Me ne andrò lontano.")  # fmt: skip
    assert exchange_text(replace(translation, data=None)) == "Previous request: переведи на итальянский\nPrevious answer: Me ne andrò lontano."


def test_other_command_exchange_is_in_the_neutral_form() -> None:
    echo = entry((Segment("en", "hello world"),), context=False, data="hello world", title="Echo", command_id="echo")
    assert exchange_text(echo) == "User's request: Echo: hello world\nAssistant's answer: hello world"
    script = replace(echo, data=None, title="Weather")
    assert exchange_text(script) == "User's request: Weather\nAssistant's answer: hello world"


def test_answer_with_several_languages_is_sent_with_rebuilt_tags() -> None:
    segments = (Segment("ru", "Слово "), Segment("it", "ciao"), Segment("ru", " значит "), Segment("ru", "привет."))
    assert answer_text(segments) == "<ru>Слово </ru><it>ciao</it><ru> значит привет.</ru>"
    assert answer_text((Segment("ru", "Один "), Segment("ru", "язык."))) == "Один язык."
    assert answer_text((Segment("ru", "Слово "), Segment(None, "Καλημέρα"))) == "Слово Καλημέρα"
    mixed = (Segment("ru", "Слово "), Segment(None, "Καλημέρα"), Segment("en", " hi"))
    assert answer_text(mixed) == "<ru>Слово </ru>Καλημέρα<en> hi</en>"


def test_format_input_layout() -> None:
    llm = entry((Segment("ru", "Ответ."),))
    echo = entry((Segment("en", "hi"),), context=False, data="hi", title="Echo")
    assert format_input([], "New question") == "New question"
    assert format_input([llm, echo], "Explain") == (
        "Previous question: tell me about rome\nPrevious answer: Ответ.\n"
        "User's request: Echo: hi\nAssistant's answer: hi\n"
        "New request: Explain"
    )
