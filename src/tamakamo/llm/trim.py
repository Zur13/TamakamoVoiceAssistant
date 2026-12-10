# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""History trimming (HIS-5, architecture 5.4 "History trimming"). The app trims; LM Studio's own
truncation is never relied on.

1. At most the three latest exchanges, and no more than the command asked for (``commands`` passes at
   most that many). For ``llm.explain`` the last exchange is the one it explains, from any command.
2. Budget: service prompt + history + request + ``max_tokens`` <= context length - 300; history <= 1200
   tokens. One token is about two characters.
3. While a limit is exceeded and more than one exchange remains, the oldest exchange is dropped.
4. If the single remaining exchange still does not fit and its answer exceeds 600 tokens, the answer is
   cut at a sentence end to 1200 characters; if it still does not fit, it is dropped.
5. If the request does not fit without history, or "explain more" keeps no exchange:
   ``context_too_long``, without calling the model.

Exchanges without answer text are skipped: they would send an empty answer. ``max_tokens`` None counts
as 0: the 300-token reserve is all an answer without a limit gets.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from tamakamo.contracts.common import Answer, Segment
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmErrorCode, LlmRequest
from tamakamo.llm.prompt import estimate_tokens, has_answer_text, history_text, request_text

MAX_EXCHANGES = 3
HISTORY_TOKENS = 1200
CONTEXT_RESERVE_TOKENS = 300
LONG_ANSWER_TOKENS = 600
CUT_ANSWER_CHARS = 1200
EXPLAIN = "llm.explain"

_SENTENCE_END = re.compile(r"[.!?…]+[\"'»”’)\]]*(?=\s|$)|\n")


@dataclass(frozen=True, slots=True)
class TrimResult:
    history: tuple[HistoryEntry, ...]
    error: LlmErrorCode | None = None
    dropped: int = 0
    cut: bool = False


def answer_plain(entry: HistoryEntry) -> str:
    return "".join(s.text for s in entry.answer.segments) if entry.answer is not None else ""


def cut_position(text: str, limit: int = CUT_ANSWER_CHARS) -> int:
    """Where to cut ``text`` to at most ``limit`` characters: after the last sentence end within the
    limit; without one, at the last space; without one, at the limit."""
    if len(text) <= limit:
        return len(text)
    best = 0
    for m in _SENTENCE_END.finditer(text, 0, limit):
        best = m.end()
    if best == 0:
        space = text.rfind(" ", 0, limit)
        best = space if space > 0 else limit
    return best


def cut_answer(entry: HistoryEntry, limit: int = CUT_ANSWER_CHARS) -> HistoryEntry:
    """The entry with its answer cut at a sentence end to at most ``limit`` characters."""
    if entry.answer is None:
        return entry
    remaining = cut_position(answer_plain(entry), limit)
    kept: list[Segment] = []
    for seg in entry.answer.segments:
        if remaining <= 0:
            break
        kept.append(Segment(seg.language, seg.text[:remaining]))
        remaining -= len(seg.text)
    while kept and not kept[-1].text.strip():
        kept.pop()
    if kept:
        kept[-1] = Segment(kept[-1].language, kept[-1].text.rstrip())
    return replace(entry, answer=Answer(segments=tuple(kept)))


def _fits(system_tokens: int, history: Sequence[HistoryEntry], message: str, max_tokens: int, budget: int) -> bool:
    hist = estimate_tokens(history_text(history))
    total = system_tokens + hist + estimate_tokens(request_text(history, message)) + max_tokens
    return hist <= HISTORY_TOKENS and total <= budget


def trim_history(req: LlmRequest, system: str, message: str, context_length: int) -> TrimResult:
    """Apply rules 1-5 to ``req.history`` for the given service prompt and new request text."""
    explain = req.action_type == EXPLAIN
    exchanges = [e for e in req.history if has_answer_text(e)][-MAX_EXCHANGES:]
    skipped = len(req.history) - len(exchanges)
    system_tokens = estimate_tokens(system)
    max_tokens = req.max_tokens or 0
    budget = context_length - CONTEXT_RESERVE_TOKENS
    if not _fits(system_tokens, [], message, max_tokens, budget):
        return TrimResult((), "context_too_long", skipped)
    if explain and not exchanges:
        return TrimResult((), "context_too_long", skipped)
    dropped = skipped
    cut = False
    while exchanges:
        if _fits(system_tokens, exchanges, message, max_tokens, budget):
            return TrimResult(tuple(exchanges), None, dropped, cut)
        if len(exchanges) > 1:
            exchanges.pop(0)
            dropped += 1
            continue
        only = exchanges[0]
        if not cut and estimate_tokens(answer_plain(only)) > LONG_ANSWER_TOKENS:
            exchanges = [cut_answer(only)]
            cut = True
            continue
        if explain:
            return TrimResult((), "context_too_long", dropped + 1, cut)
        return TrimResult((), None, dropped + 1, cut)
    return TrimResult((), None, dropped, cut)
