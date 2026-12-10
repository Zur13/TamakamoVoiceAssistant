# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""History trimming (HIS-5, architecture 5.4 rules 1-5)."""

from dataclasses import replace

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmRequest
from tamakamo.llm.prompt import estimate_tokens, format_input, history_text
from tamakamo.llm.trim import (
    CUT_ANSWER_CHARS,
    HISTORY_TOKENS,
    answer_plain,
    cut_answer,
    cut_position,
    trim_history,
)

SYSTEM = "s" * 1000  # 500 tokens


def ex(n: int, answer: str = "Short answer.", *, context: bool = True, segments: tuple[Segment, ...] | None = None) -> HistoryEntry:
    return HistoryEntry(
        id=f"e{n}", request_id=f"r{n}", t=f"2026-12-07T09:{n:02d}:00Z", source="voice", command_id="question",
        title="Question", phrase="question", data=RequestData(f"question {n}", "en"),
        answer=Answer(segments=segments or (Segment("en", answer),)), status="done", complete=True, context=context,
    )  # fmt: skip


def req(history: list[HistoryEntry], action: str = "llm.answer", max_tokens: int | None = None) -> LlmRequest:
    return LlmRequest(
        user_text="new question", command_prompt="", answer_language="en", allowed_languages=("en",),
        command_script_voices={}, global_script_voices={}, history=tuple(history), max_tokens=max_tokens,
        action_type=action,
    )  # fmt: skip


def total_tokens(history, message: str = "new question") -> int:
    return estimate_tokens(SYSTEM) + estimate_tokens(format_input(history, message))


def test_at_most_three_latest_exchanges() -> None:
    result = trim_history(req([ex(i) for i in range(5)]), SYSTEM, "new question", 8192)
    assert [e.id for e in result.history] == ["e2", "e3", "e4"]
    assert result.error is None and result.dropped == 2


def test_history_budget_of_1200_tokens_drops_the_oldest_first() -> None:
    long = "Sentence. " * 100  # 1000 characters, 500 tokens per answer
    history = [ex(1, long), ex(2, long), ex(3, long)]
    result = trim_history(req(history), SYSTEM, "new question", 100_000)
    assert [e.id for e in result.history] == ["e2", "e3"]
    assert estimate_tokens(history_text(result.history)) <= HISTORY_TOKENS


def test_context_budget_minus_300() -> None:
    history = [ex(1, "a" * 400), ex(2, "b" * 400)]
    full = total_tokens(history)
    assert trim_history(req(history), SYSTEM, "new question", full + 300).history == tuple(history)
    shorter = trim_history(req(history), SYSTEM, "new question", full + 299)
    assert [e.id for e in shorter.history] == ["e2"]


def test_max_tokens_counts() -> None:
    history = [ex(1, "a" * 400)]
    full = total_tokens(history)
    assert trim_history(req(history, max_tokens=100), SYSTEM, "new question", full + 400).history
    result = trim_history(req(history, max_tokens=100), SYSTEM, "new question", full + 399)
    assert result.history == () and result.error is None


def test_single_long_answer_is_cut_at_a_sentence_end() -> None:
    sentences = "".join(f"This is sentence number {i}. " for i in range(100))  # about 2900 characters
    result = trim_history(req([ex(1, sentences)]), SYSTEM, "new question", 100_000)
    assert result.cut and len(result.history) == 1
    cut = answer_plain(result.history[0])
    assert len(cut) <= CUT_ANSWER_CHARS and cut.endswith(".")
    assert sentences.startswith(cut)


def test_cut_answer_that_still_does_not_fit_is_dropped() -> None:
    sentences = "".join(f"This is sentence number {i}. " for i in range(100))
    result = trim_history(req([ex(1, sentences)]), SYSTEM, "new question", 1300)
    assert result.history == () and result.error is None and result.cut


def test_request_that_does_not_fit_without_history_is_context_too_long() -> None:
    result = trim_history(req([ex(1)]), SYSTEM, "x" * 2000, 1500)
    assert result.error == "context_too_long" and result.history == ()


def test_explain_keeps_the_explained_exchange_last() -> None:
    long = "Sentence. " * 130  # two of them exceed the history budget
    explained = ex(9, "Echo answer.", context=False)
    result = trim_history(req([ex(1, long), ex(2, long), explained], "llm.explain"), SYSTEM, "explain", 100_000)
    assert result.history[-1].id == "e9"
    assert [e.id for e in result.history] == ["e2", "e9"]


def test_explain_without_a_fitting_exchange_is_context_too_long() -> None:
    explained = ex(9, "x" * 3000 + ".", context=False)  # no sentence end before 1200 characters
    result = trim_history(req([explained], "llm.explain"), SYSTEM, "explain", 1100)
    assert result.error == "context_too_long"
    assert trim_history(req([], "llm.explain"), SYSTEM, "explain", 100_000).error == "context_too_long"


def test_explain_with_a_long_answer_is_cut_not_refused() -> None:
    sentences = "".join(f"Echo sentence number {i}. " for i in range(100))
    explained = ex(9, sentences, context=False)
    result = trim_history(req([explained], "llm.explain"), SYSTEM, "explain", 2000)
    assert result.error is None and result.cut and result.history[0].id == "e9"


def test_exchanges_without_answer_text_are_skipped() -> None:
    empty = replace(ex(2), answer=Answer(standard="llm_empty"))
    deleted = replace(ex(3), answer=None)
    result = trim_history(req([ex(1), empty, deleted]), SYSTEM, "new question", 8192)
    assert [e.id for e in result.history] == ["e1"]


def test_cut_position() -> None:
    assert cut_position("Short.", 10) == 6
    assert cut_position("One. Two. Three four five six", 12) == 9
    assert cut_position("«Цитата.» Дальше идёт длинный текст", 20) == 9
    assert cut_position("Line one\nline two is long", 12) == 9
    assert cut_position("no sentence end here at all", 12) == 11  # last space
    assert cut_position("x" * 30, 12) == 12


def test_cut_answer_keeps_segment_languages() -> None:
    segments = (Segment("ru", "Первое предложение. "), Segment("it", "Seconda frase. "), Segment("ru", "Третье."))
    cut = cut_answer(ex(1, segments=segments), limit=40)
    assert cut.answer is not None
    assert cut.answer.segments == (Segment("ru", "Первое предложение. "), Segment("it", "Seconda frase."))
