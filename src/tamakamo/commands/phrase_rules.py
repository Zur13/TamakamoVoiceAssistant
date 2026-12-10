# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Phrase rules of a command (CMD-3, CMD-24), checked on save and on the Commands page.

**Refused** (``error``): a word outside the recogniser vocabulary (``unknown_words``, from the
``PhraseChecker`` port); a phrase equal to another command's phrase (``duplicate``) or equal to its
beginning in whole words, either way (``prefix``); a reserved word of the built-in "stop" outside "stop"
(``reserved``); the same phrase twice in one command (``repeated``).

**Warned** (``warning``): letter similarity of two commands' phrases at 85 % or more (``similar``; strong
from 90 %, similarity = 1 - Levenshtein distance / length of the longer string, on the normal form);
similar words between phrases from 0.7 (``similar_word``); a single-word phrase (one word, or under five
letters; ``single_word``), more strongly when another phrase is 60 % similar or shares a root of five or
more letters (``single_word_risky``). A similar unconfigured phrase may be taken for the configured one.
"""

from collections.abc import Callable, Mapping, Sequence

from tamakamo.contracts.commands import PhraseFinding
from tamakamo.contracts.input import PhraseIssue
from tamakamo.core.phrases import is_single_word, normalize

SIMILAR, STRONG, WORD_SIMILAR, RISKY_SIMILAR, ROOT = 0.85, 0.90, 0.7, 0.6, 5


def similarity(a: str, b: str) -> float:
    """1 - Levenshtein distance / length of the longer string."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return 1.0 - previous[-1] / max(len(a), len(b))


def _shares_root(a: str, b: str) -> bool:
    return any(len(x) >= ROOT and len(y) >= ROOT and x[:ROOT] == y[:ROOT] for x in a.split() for y in b.split())


def check_phrases(
    command_id: str,
    phrases: Sequence[str],
    others: Mapping[str, Sequence[str]],
    *,
    reserved: Sequence[str] = (),
    stop_id: str = "stop",
    vocabulary: Callable[[list[str]], list[PhraseIssue]] | None = None,
) -> list[PhraseFinding]:
    """Findings for ``phrases`` of ``command_id`` against the enabled ``others`` (id -> phrases) of the
    same command language. ``vocabulary`` is the ``PhraseChecker`` bound to that language."""
    findings: list[PhraseFinding] = []
    normal = [(p, normalize(p)) for p in phrases if normalize(p)]
    seen: set[str] = set()
    for phrase, n in normal:
        if n in seen:
            findings.append(PhraseFinding(phrase, "error", "repeated"))
        seen.add(n)
    if vocabulary is not None:
        for issue in vocabulary([p for p, _ in normal]):
            findings.append(PhraseFinding(issue.phrase, "error", "unknown_words", words=tuple(issue.unknown_words)))
    reserved_words = {normalize(w) for w in reserved}
    other_normal = [(cid, p, normalize(p)) for cid, ps in others.items() if cid != command_id for p in ps if normalize(p)]
    for phrase, n in normal:
        words = n.split()
        if command_id != stop_id:
            hits = tuple(w for w in words if w in reserved_words)
            if hits:
                findings.append(PhraseFinding(phrase, "error", "reserved", other_command=stop_id, words=hits))
        risky = False
        for cid, other, on in other_normal:
            if on == n:
                findings.append(PhraseFinding(phrase, "error", "duplicate", cid, other))
                continue
            ow = on.split()
            if ow[: len(words)] == words or words[: len(ow)] == ow:
                findings.append(PhraseFinding(phrase, "error", "prefix", cid, other))
                continue
            score = similarity(n, on)
            if score >= SIMILAR:
                findings.append(PhraseFinding(phrase, "warning", "similar", cid, other, round(score, 2), strong=score >= STRONG))
            else:
                pairs = [(w, o) for w in words for o in ow if w != o and similarity(w, o) >= WORD_SIMILAR]
                if pairs:
                    findings.append(PhraseFinding(phrase, "warning", "similar_word", cid, other,
                                                  round(max(similarity(w, o) for w, o in pairs), 2),
                                                  tuple(dict.fromkeys(w for w, _ in pairs))))  # fmt: skip
            if score >= RISKY_SIMILAR or _shares_root(n, on):
                risky = True
        if is_single_word(n):
            findings.append(PhraseFinding(phrase, "warning", "single_word_risky" if risky else "single_word"))
    return findings


def refused(findings: Sequence[PhraseFinding]) -> bool:
    return any(f.level == "error" for f in findings)
