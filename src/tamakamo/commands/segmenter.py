# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sentence segmenter (RUN-8, RUN-14, section 6.15 "Lines", section 5.4 rule 6).

Input: answer text in pieces, each with a language (``LlmDelta`` from the service, echo text, a
"repeat" from history). Output: sentences as consecutive language parts sharing a ``sentence_id``.

- A sentence ends after ``.``, ``!``, ``?`` or ``…`` (a run of them, plus closing quotes or brackets)
  followed by white space, and at every line break. A period right after a number that starts a line
  (``1. First step``) or after a lone number (``5. Mai``) does not end a sentence.
- The line break stays at the end of the sentence's last part, so the speech-text cleaner knows where
  a line starts.
- Text after a sentence end starts the next sentence; spaces between sentences are dropped.
- A sentence longer than ``max_chars`` without an end is cut at its last space, so speech can start.
- The result depends only on the text, never on how it was cut into pieces: streaming parsing equals
  parsing the complete answer.
"""

from dataclasses import dataclass

ENDS = ".!?…"
CLOSERS = "\"'»”’)]"


@dataclass(frozen=True, slots=True)
class SentencePart:
    text: str
    language: str | None
    sentence_id: int
    last: bool
    """True for the last part of its sentence."""


class Segmenter:
    """Not thread-safe; one per answer."""

    def __init__(self, first_id: int = 0, max_chars: int = 400) -> None:
        self._next_id = first_id
        self._max = max_chars
        self._parts: list[list[str | None]] = []  # [[language, text], ...] of the open sentence

    def feed(self, text: str, language: str | None) -> list[SentencePart]:
        if not text:
            return []
        if self._parts and self._parts[-1][0] == language:
            self._parts[-1][1] = (self._parts[-1][1] or "") + text  # type: ignore[operator]
        else:
            self._parts.append([language, text])
        return self._split(final=False)

    def flush(self) -> list[SentencePart]:
        """End of the answer: whatever remains is the last sentence."""
        return self._split(final=True)

    # --- internals --------------------------------------------------------------------------------

    def _joined(self) -> str:
        return "".join(t for _, t in self._parts)  # type: ignore[misc]

    def _split(self, final: bool) -> list[SentencePart]:
        out: list[SentencePart] = []
        while True:
            text = self._joined()
            if not text:
                return out
            stripped = len(text) - len(text.lstrip(" \t"))
            if stripped:
                self._take(stripped)  # spaces between sentences
                continue
            end = _sentence_end(text, final)
            if end is None and len(text) > self._max:
                cut = text.rfind(" ", 0, self._max)
                end = cut + 1 if cut > 0 else self._max
            if end is None:
                if final:
                    end = len(text)
                else:
                    return out
            out.extend(self._emit(end))
            if final and not self._joined().strip(" \t"):
                self._parts.clear()
                return out

    def _take(self, count: int) -> list[tuple[str | None, str]]:
        """Remove ``count`` characters from the front, returning them as (language, text) parts."""
        taken: list[tuple[str | None, str]] = []
        while count and self._parts:
            language, text = self._parts[0]
            assert text is not None
            if len(text) <= count:
                taken.append((language, text))
                count -= len(text)
                self._parts.pop(0)
            else:
                taken.append((language, text[:count]))
                self._parts[0][1] = text[count:]
                count = 0
        return taken

    def _emit(self, end: int) -> list[SentencePart]:
        pieces = [(lang, text) for lang, text in self._take(end) if text]
        # Trailing spaces belong to no part; a line break stays.
        while pieces and not pieces[-1][1].strip(" \t") and "\n" not in pieces[-1][1]:
            pieces.pop()
        if pieces:
            lang, text = pieces[-1]
            if text.endswith("\n"):
                pieces[-1] = (lang, text.rstrip(" \t\r\n") + "\n")
            else:
                pieces[-1] = (lang, text.rstrip(" \t"))
        pieces = [(lang, text) for lang, text in pieces if text]
        if not any(text.strip() for _, text in pieces):
            return []  # a blank line: the previous sentence already carries its line break
        sid = self._next_id
        self._next_id += 1
        return [SentencePart(text, lang, sid, i == len(pieces) - 1) for i, (lang, text) in enumerate(pieces)]


def _sentence_end(text: str, final: bool) -> int | None:
    """Index just after the end of the first sentence in ``text``, or None if undecided."""
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            return i + 1
        if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
            return i + 2
        if ch in ENDS:
            j = i
            while j < n and text[j] in ENDS:
                j += 1
            while j < n and text[j] in CLOSERS:
                j += 1
            if j >= n:
                return j if final else None  # the next piece decides
            if text[j] in " \t\n\r" and not _number_dot(text, i):
                if text[j] == "\n":
                    return j + 1
                return j
            i = j
            continue
        i += 1
    return None


def _number_dot(text: str, dot: int) -> bool:
    """A period directly after a lone number: a list number or an ordinal date, not a sentence end."""
    if text[dot] != ".":
        return False
    k = dot
    while k > 0 and text[k - 1].isdigit():
        k -= 1
    if k == dot:
        return False
    return k == 0 or text[k - 1] in " \t\n"
