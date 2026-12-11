# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``PromptBuilder``: the service prompt (D21, LLM-14, architecture 5.4) and the request text.

The service prompt is the shipped file ``service_prompt.txt``: one section per part of LLM-14, the
environment part (e) first. ``PromptBuilder.build`` fills it in for one request: (e) always, the
recognition hint (a) only for ``llm.answer`` and ``llm.explain`` while the switch is on, the style (b),
and the languages (c) with the command's answer language named. The dialogue history (d) is not part
of this text; it goes into the request text (``format_input``).

The functions below build the request text the way LM Studio's ``/api/v1/chat`` takes it in its field
``input`` (architecture 5.4 "Sending to LM Studio", 6.9): "Previous question" / "Previous answer" pairs
for ``llm.*`` exchanges, a "User's request" / "Assistant's answer" pair for an exchange of another
command (the exchange "explain more" explains), oldest first, then "New request". The service uses the
same functions to measure the history budget, so what it measures is what is sent.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from tamakamo.contracts.common import Segment
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmRequest
from tamakamo.core.languages import english_name, primary_subtag
from tamakamo.core.template import Template, TemplateError
from tamakamo.llm import examples as prompt_examples

PROMPT_FILE = Path(__file__).with_name("service_prompt.txt")

ENVIRONMENT = "environment"  # part (e)
RECOGNITION_HINT = "recognition_hint"  # part (a)
STYLE = "style"  # part (b)
LANGUAGES = "languages"  # part (c)
SECTIONS = (ENVIRONMENT, RECOGNITION_HINT, STYLE, LANGUAGES)
PART_LETTERS = {ENVIRONMENT: "e", RECOGNITION_HINT: "a", STYLE: "b", LANGUAGES: "c"}

HINT_ACTION_TYPES = frozenset({"llm.answer", "llm.explain"})
"""Action types whose prompt carries the recognition hint (a); ``llm.translate`` does not (CMD-8)."""

PROMPT_NAMES = frozenset({"answer_language", "languages", "inline_example", "examples"})
"""Placeholders of the service prompt file."""

MAX_PROMPT_TOKENS = 600
"""LLM-14: the service prompt stays within 600 tokens of the reference models' tokenizers."""
PROMPT_CHARS_PER_TOKEN = 3.5
"""Bound for the build check of ``MAX_PROMPT_TOKENS``: the lowest characters-per-token ratio measured
on the reference models (3.9 for the prototype's prompt with Russian examples, 4.5-4.7 for English
text, on Mistral Small 3.2); the live test measures real tokens."""
CHARS_PER_TOKEN = 2
"""HIS-5 budget rule (history, context length): one token is about two characters; it errs on the safe
side, which the context budget needs."""

# Labels of the request text (sent to the model, English, architecture 6.9).
PREVIOUS_QUESTION = "Previous question: "
PREVIOUS_REQUEST = "Previous request: "
PLAIN_QUESTION = "question"
"""The built-in question command: its data is the question itself, sent without its title."""
PREVIOUS_ANSWER = "Previous answer: "
USER_REQUEST = "User's request: "
ASSISTANT_ANSWER = "Assistant's answer: "
NEW_REQUEST = "New request: "

_SECTION_RE = re.compile(r"^\[([a-z_]+)\]\s*$")
_VERSION_RE = re.compile(r"^version:\s*(\d+)\s*$")


def estimate_tokens(text: str) -> int:
    """Tokens of a text by the app's rule: one token is about two characters (HIS-5)."""
    return -(-len(text) // CHARS_PER_TOKEN)


def prompt_token_bound(text: str) -> int:
    """Upper bound of the service prompt's real tokens for the LLM-14 size check."""
    return -int(-len(text) // PROMPT_CHARS_PER_TOKEN)


class PromptError(ValueError):
    """The service prompt file is malformed (a build error: the file is shipped)."""


@dataclass(frozen=True, slots=True)
class PromptSection:
    name: str
    text: str
    template: Template


class PromptBuilder:
    """Builds the read-only, versioned service prompt for every LLM request (D21)."""

    def __init__(self, text: str | None = None) -> None:
        raw = PROMPT_FILE.read_text(encoding="utf-8") if text is None else text
        self.version, sections = _parse(raw)
        self._sections = {s.name: s for s in sections}
        self._order = tuple(s.name for s in sections)

    @property
    def sections(self) -> tuple[str, ...]:
        """Section names in file order; the environment part comes first."""
        return self._order

    def section_text(self, name: str) -> str:
        """The raw text of a section, placeholders unfilled."""
        return self._sections[name].text

    def environment(self) -> str:
        """Part (e) as sent; it has no placeholders."""
        return self._sections[ENVIRONMENT].template.render({})

    def display_text(self) -> str:
        """The whole prompt for the read-only view on the LLM page (LLM-12)."""
        return "\n\n".join(f"[{name}]\n{self._sections[name].text}" for name in self._order)

    def parts(self, action_type: str, recognition_hint: bool) -> tuple[str, ...]:
        """The sections a request of ``action_type`` gets, in order."""
        hint = recognition_hint and action_type in HINT_ACTION_TYPES
        return tuple(name for name in self._order if name != RECOGNITION_HINT or hint)

    def build(self, req: LlmRequest, recognition_hint: bool) -> str:
        """The service prompt of one request, all placeholders filled in."""
        codes = tag_codes(req.allowed_languages, req.answer_language)
        inline, dialogues = prompt_examples.build(primary_subtag(req.answer_language), codes)
        values = {
            "answer_language": english_name(req.answer_language),
            "languages": language_list(req.allowed_languages, req.answer_language),
            "inline_example": inline,
            "examples": dialogues,
        }
        parts = self.parts(req.action_type, recognition_hint)
        return "\n".join(self._sections[name].template.render(values) for name in parts)


def _parse(raw: str) -> tuple[int, list[PromptSection]]:
    version: int | None = None
    sections: list[tuple[str, list[str]]] = []
    for number, line in enumerate(raw.splitlines(), 1):
        if line.startswith("#"):
            continue
        if (m := _VERSION_RE.match(line)) and not sections:
            version = int(m.group(1))
            continue
        if m := _SECTION_RE.match(line):
            sections.append((m.group(1), []))
            continue
        if not sections:
            if line.strip():
                raise PromptError(f"line {number}: text before the first section")
            continue
        sections[-1][1].append(line)
    if version is None:
        raise PromptError("no version line")
    names = [name for name, _ in sections]
    if sorted(names) != sorted(SECTIONS) or len(set(names)) != len(names):
        raise PromptError(f"sections must be exactly {', '.join(SECTIONS)}; found {', '.join(names)}")
    if names[0] != ENVIRONMENT:
        raise PromptError("the environment section must come first")
    out: list[PromptSection] = []
    for name, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            raise PromptError(f"section {name} is empty")
        try:
            template = Template(text, allowed=PROMPT_NAMES)
        except TemplateError as exc:
            raise PromptError(f"section {name}: {exc}") from None
        out.append(PromptSection(name, text, template))
    return version, out


def tag_codes(allowed_languages: Iterable[str], answer_language: str) -> tuple[str, ...]:
    """Language keys whose tags are valid: the output profile, else the answer language alone."""
    codes: list[str] = []
    for code in allowed_languages:
        key = primary_subtag(code)
        if key and key not in codes:
            codes.append(key)
    return tuple(codes) if codes else (primary_subtag(answer_language),)


def language_list(allowed_languages: Iterable[str], answer_language: str) -> str:
    """``<ru>...</ru> Russian, <en>...</en> English`` for the languages section."""
    codes = tag_codes(allowed_languages, answer_language)
    return ", ".join(f"<{code}>...</{code}> {english_name(code)}" for code in codes)


# --- request text ---------------------------------------------------------------------------------


def final_message(req: LlmRequest) -> str:
    """The new request (architecture 5.4 "Substitutions"): ``command_prompt`` when it is set, else
    ``user_text``; surrounding whitespace removed. Empty means nothing may be sent.

    ``command_prompt`` arrives filled in: ``commands`` renders the command's template (CMD-9, CMD-8;
    for "explain more" the template from ``builtin\\<lang>.yaml``) with ``{data}``,
    ``{answer_language}`` and, for a translation, ``{from_language}`` and ``{to_language}``, which only
    it knows. The service never parses it again, so braces in user text stay as they are.
    """
    text = req.command_prompt if req.command_prompt.strip() else req.user_text
    return text.strip()


def has_answer_text(entry: HistoryEntry) -> bool:
    return entry.answer is not None and any(s.text.strip() for s in entry.answer.segments)


def merge_segments(segments: Iterable[Segment]) -> list[Segment]:
    """Adjacent segments of one language joined; empty segments dropped."""
    out: list[Segment] = []
    for seg in segments:
        if not seg.text:
            continue
        if out and out[-1].language == seg.language:
            out[-1] = Segment(seg.language, out[-1].text + seg.text)
        else:
            out.append(seg)
    return out


def answer_text(segments: Sequence[Segment]) -> str:
    """The answer as the model should see it: with tags rebuilt from its segments when it holds more
    than one language (LNG-7), plain otherwise. Text no voice could speak (``language`` None) stays
    without a tag."""
    merged = merge_segments(segments)
    languages = {s.language for s in merged if s.language is not None and s.text.strip()}
    if len(languages) <= 1:
        return "".join(s.text for s in merged).strip()
    parts = [f"<{s.language}>{s.text}</{s.language}>" if s.language is not None else s.text for s in merged]
    return "".join(parts).strip()


def exchange_text(entry: HistoryEntry) -> str:
    """One exchange of the history as two lines.

    ``context`` True (an ``llm.*`` exchange): for the built-in question, "Previous question" (its data
    text or, without data, the command phrase); for another ``llm.*`` command, "Previous request" with
    the command title before the data, so the model knows what was asked (a translation's data alone
    read as a question, 2026-12-11); then "Previous answer". Otherwise the neutral form of another
    command: "User's request" (the command title and its data text) and "Assistant's answer"
    (architecture 6.9).
    """
    data = entry.data.text.strip() if entry.data is not None and entry.data.text else ""
    answer = answer_text(entry.answer.segments) if entry.answer is not None else ""
    if entry.context and entry.command_id == PLAIN_QUESTION:
        question = data or (entry.phrase or "").strip() or entry.title
        return f"{PREVIOUS_QUESTION}{question}\n{PREVIOUS_ANSWER}{answer}"
    if entry.context:
        request = f"{entry.title}: {data}" if data else entry.title
        return f"{PREVIOUS_REQUEST}{request}\n{PREVIOUS_ANSWER}{answer}"
    request = f"{entry.title}: {data}" if data else entry.title
    return f"{USER_REQUEST}{request}\n{ASSISTANT_ANSWER}{answer}"


def history_text(history: Sequence[HistoryEntry]) -> str:
    """The history part of the request text, oldest first; empty without history."""
    return "\n".join(exchange_text(e) for e in history)


def request_text(history: Sequence[HistoryEntry], message: str) -> str:
    """The part after the history: the new request, labelled when history precedes it."""
    return f"{NEW_REQUEST}{message}" if history else message


def format_input(history: Sequence[HistoryEntry], message: str) -> str:
    """The whole request text (LM Studio field ``input``)."""
    head = history_text(history)
    tail = request_text(history, message)
    return f"{head}\n{tail}" if head else tail
