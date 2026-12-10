# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech-text cleaner (architecture 6.15, RUN-14).

Removes Markdown, HTML, URLs, emoji and similar from the copy of a text that goes to the speech
synthesiser. Letters, words and numbers of normal text are never changed. The speech sink creates one
``SpeechTextCleaner`` per request, calls ``clean`` for every ``result.say`` part in arrival order and
``finish`` when the request's text ends (``result.done`` or ``result.error``). A standard response is
cleaned on its own with ``clean_text``.

**Input model.** The parts of a request are consecutive pieces of its text. A part ends

- at white space: the segmenter drops the spaces between sentences, so a change of ``sentence_id``
  between two calls counts as one space;
- at a line break, which stays at the end of the part (section 6.15 "Lines");
- before a letter whose language differs from the text before it (a script change, section 5.4
  rule 1: text without letters joins the preceding word).

So the character after a part is white space or a letter. At the end of every call the cleaner decides
everything that comes out the same for both, and keeps back only what does not: a line-start mark
(``-``, ``##``, ``1.``, a rule line), an emphasis run, a link text up to ``](``, an HTML tag up to
``>``, an e-mail address up to the character after ``@``, ``www.`` without a host, and a run of
repeated punctuation after a digit. The held text keeps the language of the part it came from: it is
returned by a later call as its own ``Speak`` item with that language, so cleaning never changes the
language of a word (LNG-13). Normal text ending a sentence (``word.``, ``word?``) is never held. With
this, cleaning the parts gives the same spoken text and notes as cleaning the whole lines, for every
split of that kind. ``finish`` decides the rest as if a line break followed.

Two consequences of the model, both for addresses split between language parts right after a dot:
``ivan.петров@почта.рф`` speaks ``ivan.`` and a URL whose host changes script after a dot
(``пример.com``) speaks the part after the dot. ``www.пример.рф``, ``https://пример.рф/путь``,
``ivan@почта.рф`` and ``https://example.com/путь`` are removed whole.

**Rules** (in the order of section 6.15; the line rules allow spaces or tabs before their marks):

- ``code_block``: a line starting with three or more backticks or tildes opens a block; a line starting
  with at least as many of the same character closes it (the rest of that line belongs to the block);
  an unterminated block runs to the end of the text. Nothing of it is spoken.
- ``table``: a run of lines starting with ``|``; nothing of it is spoken. A blank line ends it.
- ``code_block`` and ``table`` queue a ``Note`` when they start, unless nothing (no letter or digit
  with a language) was spoken since the last note. Its language is the one with the most letters spoken
  so far in the request, else that of the first mark of the opening line.
- ``rule``: a line of at least three marks made only of ``- = * _ : |`` and spaces.
- ``heading``: one to six ``#`` and a space; ``quote``: ``>`` (once per line); ``list``: a bullet
  ``- * + •`` and a space (removed, also a following task box ``[ ]``/``[x]``) or a number with ``.``
  or ``)`` and a space (kept). Quote and list marks may follow each other (``> - item``).
- ``html``: a tag whose name is an HTML element (lower case, or upper case of two or more letters, so
  ``List<T>`` and ``Box<A>`` stay), with or without attributes.
- ``link``: ``[text](target)`` and ``![text](target)`` speak the text.
- ``url``: ``http://``, ``https://``, ``ftp://``, ``mailto:``, ``www.``, an e-mail address, and an
  autolink ``<https://...>``. Trailing ``.,;:!?')]}*_~…`` stay outside the URL unless more URL follows;
  parentheses inside the URL are balanced.
- ``inline_code``: backticks are removed (counted per opening run). Inside inline code the text stays:
  HTML, link, emphasis and punctuation rules do not apply there; URL, pipe and emoji rules do.
- ``emphasis``: a run of ``*`` or ``_``, or of two or more ``~``, that touches a word on one side only
  (CommonMark flanking); between two word characters it stays (``snake_case``, ``2*3``); with spaces on
  both sides it is punctuation. Counted per run.
- ``pipe``: ``|`` outside a table becomes a space (counted per run).
- ``emoji``: ``Extended_Pictographic`` (Unicode 15) with skin tones, variation selectors, keycap,
  regional indicators, tag characters and joiners after an emoji (counted per run).
- ``punctuation``: a run of one repeated punctuation mark becomes one mark, three or more dots one
  ``…``; between digits (``1..5``) the run stays. Brackets and parentheses are not collapsed.
- ``empty``: a part with something other than white space of which nothing was emitted, counted once
  all of its characters are decided.

A removed HTML tag, URL or emoji acts as a soft separator: a space between two words, none before
closing punctuation (``Done ✅.`` gives ``Done.``). White space and line breaks become single spaces;
every ``Speak`` is trimmed and never empty. Control characters are dropped. Text with
``language=None`` passes through the same rules and comes back as ``Speak(text, None)``, which the sink
does not synthesise; it never counts as spoken for the note.
"""

import bisect
import logging
import re
import unicodedata
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

__all__ = ["KINDS", "Note", "Speak", "SpeechTextCleaner", "clean_text", "is_emoji"]

log = logging.getLogger(__name__)

KINDS: Final = (
    "code_block",
    "table",
    "rule",
    "heading",
    "quote",
    "list",
    "html",
    "link",
    "url",
    "inline_code",
    "emphasis",
    "pipe",
    "emoji",
    "punctuation",
    "empty",
)


@dataclass(frozen=True, slots=True)
class Speak:
    """Cleaned text for the synthesiser, never empty. ``language`` None: no voice, not synthesised."""

    text: str
    language: str | None


@dataclass(frozen=True, slots=True)
class Note:
    """Queue the ``not_spoken`` response here, in this language (section 4.6, delivery rule 1)."""

    language: str | None


# --- character tables -----------------------------------------------------------------------------

# Extended_Pictographic, Unicode 15.0 (emoji-data.txt), merged ranges.
_EXTENDED_PICTOGRAPHIC: Final = (
    (0x00A9, 0x00A9), (0x00AE, 0x00AE), (0x203C, 0x203C), (0x2049, 0x2049), (0x2122, 0x2122),
    (0x2139, 0x2139), (0x2194, 0x2199), (0x21A9, 0x21AA), (0x231A, 0x231B), (0x2328, 0x2328),
    (0x2388, 0x2388), (0x23CF, 0x23CF), (0x23E9, 0x23F3), (0x23F8, 0x23FA), (0x24C2, 0x24C2),
    (0x25AA, 0x25AB), (0x25B6, 0x25B6), (0x25C0, 0x25C0), (0x25FB, 0x25FE), (0x2600, 0x2605),
    (0x2607, 0x2612), (0x2614, 0x2685), (0x2690, 0x2705), (0x2708, 0x2712), (0x2714, 0x2714),
    (0x2716, 0x2716), (0x271D, 0x271D), (0x2721, 0x2721), (0x2728, 0x2728), (0x2733, 0x2734),
    (0x2744, 0x2744), (0x2747, 0x2747), (0x274C, 0x274C), (0x274E, 0x274E), (0x2753, 0x2755),
    (0x2757, 0x2757), (0x2763, 0x2767), (0x2795, 0x2797), (0x27A1, 0x27A1), (0x27B0, 0x27B0),
    (0x27BF, 0x27BF), (0x2934, 0x2935), (0x2B05, 0x2B07), (0x2B1B, 0x2B1C), (0x2B50, 0x2B50),
    (0x2B55, 0x2B55), (0x3030, 0x3030), (0x303D, 0x303D), (0x3297, 0x3297), (0x3299, 0x3299),
    (0x1F000, 0x1F0FF), (0x1F10D, 0x1F10F), (0x1F12F, 0x1F12F), (0x1F16C, 0x1F171),
    (0x1F17E, 0x1F17F), (0x1F18E, 0x1F18E), (0x1F191, 0x1F19A), (0x1F1AD, 0x1F1E5),
    (0x1F201, 0x1F20F), (0x1F21A, 0x1F21A), (0x1F22F, 0x1F22F), (0x1F232, 0x1F23A),
    (0x1F23C, 0x1F23F), (0x1F249, 0x1F3FA), (0x1F400, 0x1F53D), (0x1F546, 0x1F64F),
    (0x1F680, 0x1F6FF), (0x1F774, 0x1F77F), (0x1F7D5, 0x1F7FF), (0x1F80C, 0x1F80F),
    (0x1F848, 0x1F84F), (0x1F85A, 0x1F85F), (0x1F888, 0x1F88F), (0x1F8AE, 0x1F8FF),
    (0x1F90C, 0x1F93A), (0x1F93C, 0x1F945), (0x1F947, 0x1FAFF), (0x1FC00, 0x1FFFD),
)  # fmt: skip

# Emoji components that are always removed: keycap, variation selectors, regional indicators (flag
# letters), skin-tone modifiers, tag characters (subdivision flags). The joiner U+200D is removed only
# after an emoji.
_EMOJI_COMPONENTS: Final = (
    (0x20E3, 0x20E3), (0xFE0E, 0xFE0F), (0x1F1E6, 0x1F1FF), (0x1F3FB, 0x1F3FF), (0xE0020, 0xE007F),
)  # fmt: skip

_EMOJI_RANGES = sorted(_EXTENDED_PICTOGRAPHIC + _EMOJI_COMPONENTS)
_EMOJI_STARTS = [start for start, _ in _EMOJI_RANGES]
_EMOJI_ENDS = [end for _, end in _EMOJI_RANGES]
_ZWJ: Final = "\u200d"


def is_emoji(ch: str) -> bool:
    """True for an ``Extended_Pictographic`` character or an emoji component other than the joiner."""
    cp = ord(ch)
    if cp < 0xA9:
        return False
    k = bisect.bisect_right(_EMOJI_STARTS, cp) - 1
    return k >= 0 and cp <= _EMOJI_ENDS[k]


_HTML_ELEMENTS: Final = frozenset(
    """a abbr acronym address area article aside audio b base bdi bdo big blink blockquote body br
    button canvas caption center cite code col colgroup data datalist dd del details dfn dialog dir div
    dl dt em embed fieldset figcaption figure font footer form frame frameset h1 h2 h3 h4 h5 h6 head
    header hgroup hr html i iframe img input ins kbd label legend li link main map mark marquee math
    menu meta meter nav nobr noframes noscript object ol optgroup option output p param picture
    plaintext pre progress q rp rt ruby s samp script search section select slot small source span
    strike strong style sub summary sup svg table tbody td template textarea tfoot th thead time title
    tr track tt u ul var video wbr""".split()
)

_AUTOLINK: Final = re.compile(
    r"(?:(?i:https?://|ftp://|mailto:|www\.)\S+|[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+)"
)

_LINE_BREAKS: Final = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_RULE_MARKS: Final = frozenset("-=*_:|")
_BULLETS: Final = frozenset("-*+•")
_RUN_EXTRA: Final = frozenset("._%+-")  # inside a word: may still be an e-mail local part
_URL_TRAIL: Final = frozenset(".,;:!?')]}*_~…")  # end a URL unless more URL follows
_URL_STOP: Final = frozenset("<>\"`|{}\\^«»“”„[")  # never part of a bare URL
_NO_COLLAPSE: Final = frozenset("[]()")
_NO_SPACE_BEFORE: Final = frozenset(".,!?;:…)]}»")
_SCHEMES: Final = frozenset(("http", "https", "ftp"))

_RUN_MAX: Final = 100  # longer than any e-mail local part
_TAG_MAX: Final = 512
_LINK_MAX: Final = 300  # link text, in characters
_TARGET_MAX: Final = 2048
_PFX_MAX: Final = 256
_HOLD_MAX: Final = 32  # a longer run of marks is decided at the end of a part without waiting

# How a stage may treat the end of what it has seen.
_MORE: Final = 0  # more characters of this part follow
_CALL_END: Final = 1  # end of a part: the next character is white space or a letter (see above)
_LINE_END: Final = 2  # a line break or the end of the text follows

_NORMAL, _URL, _TARGET = 0, 1, 2
_WS, _PUNCT, _WORD = 0, 1, 2

_Item = tuple[str, str | None, int]  # character, language, serial number of its part


def _cls(ch: str) -> int:
    """Flanking class of a character: white space, punctuation or symbol, word."""
    if ch.isspace():
        return _WS
    if unicodedata.category(ch)[0] in "PSC":
        return _PUNCT
    return _WORD


def _is_run_char(ch: str) -> bool:
    return ch.isalnum() or ch in _RUN_EXTRA or unicodedata.category(ch)[0] == "M"


def _valid_local(run: str) -> bool:
    return run[0] != "." and run[-1] != "." and ".." not in run


def _is_element(name: str) -> bool:
    if not (name.islower() or (name.isupper() and len(name) > 1)):
        return False
    return name.lower() in _HTML_ELEMENTS


def _dropped(ch: str) -> bool:
    """Control characters and lone surrogates never reach the synthesiser."""
    return unicodedata.category(ch) in ("Cc", "Cs")


# --- output side ----------------------------------------------------------------------------------

_SPACE, _SOFT = 2, 1


class _Writer:
    """Single spaces, soft separators, link text held until it is decided, letters per language."""

    def __init__(self) -> None:
        self.out: list[tuple[str, str | None] | Note] = []
        self.pending = 0  # 0 nothing, 1 soft separator, 2 space, 3 space followed by a removal
        self.last = ""  # last emitted character of the request
        self.hold: list[tuple[int, str, str | None, int]] | None = None  # (op, ch, language, serial)
        self.hold_open: _Item | None = None  # "[" or "![" of the held link
        self.letters: dict[str, int] = {}
        self.since_note = True  # a letter or digit with a language was emitted since the last note
        self.spoke: set[int] = set()

    def text(self, ch: str, language: str | None, serial: int) -> None:
        if self.hold is not None:
            self.hold.append((0, ch, language, serial))
        else:
            self._emit(ch, language, serial)

    def space(self) -> None:
        if self.hold is not None:
            self.hold.append((_SPACE, "", None, 0))
        else:
            self.pending = _SPACE

    def soft(self) -> None:
        if self.hold is not None:
            self.hold.append((_SOFT, "", None, 0))
        else:
            self.pending = 3 if self.pending >= _SPACE else _SOFT

    def note(self, language: str | None) -> None:
        self.out.append(Note(language))
        self.since_note = False

    def open_link(self, mark: str, language: str | None, serial: int) -> None:
        self.hold = []
        self.hold_open = (mark, language, serial)

    def commit_link(self) -> None:
        self._release(None)

    def fail_link(self) -> None:
        self._release(self.hold_open)

    def first_held(self) -> int | None:
        """Serial of the earliest held character (the link's opening bracket), if any."""
        return self.hold_open[2] if self.hold_open is not None else None

    def _release(self, opened: _Item | None) -> None:
        ops = self.hold or []
        self.hold = None
        self.hold_open = None
        if opened is not None:
            for ch in opened[0]:
                self._emit(ch, opened[1], opened[2])
        for op, ch, language, serial in ops:
            if op == 0:
                self._emit(ch, language, serial)
            elif op == _SPACE:
                self.space()
            else:
                self.soft()

    def _emit(self, ch: str, language: str | None, serial: int) -> None:
        pending, last = self.pending, self.last
        if pending and last:
            if (
                pending == _SPACE
                or (pending == 3 and ch not in _NO_SPACE_BEFORE)
                or (last.isalnum() and ch.isalnum())
            ):
                self.out.append((" ", language))
        self.pending = 0
        self.out.append((ch, language))
        self.last = ch
        self.spoke.add(serial)
        if language is not None and ch.isalnum():
            self.since_note = True
            if ch.isalpha():
                self.letters[language] = self.letters.get(language, 0) + 1


# --- inline stage ---------------------------------------------------------------------------------


class _Inline:
    """Inline rules over the decided part of a line; holds back only undecided constructs."""

    def __init__(self, writer: _Writer, counts: dict[str, int]) -> None:
        self.w = writer
        self.counts = counts
        self.buf: list[_Item] = []
        self.reset()

    def reset(self) -> None:
        self.mode = _NORMAL
        self.depth = 0  # parentheses inside a URL or link target
        self.host = False  # the URL has a letter or digit after its scheme
        self.mode_chars = 0
        self.code = False  # inside inline code
        self.prev = " "  # the last character consumed on this line (a space at the line start)
        self.prev_emoji = False
        self.emoji_step = False
        self.plain = 0  # characters at the head already decided not to start an address
        self.link: list[int] | None = None  # [bracket depth, characters] of an open link text

    def end_line(self) -> None:
        self.run(_LINE_END)
        if self.link is not None:
            self.w.fail_link()
        self.reset()

    def run(self, end: int) -> None:
        buf = self.buf
        i = 0
        stalls = 0
        while i < len(buf):
            n = self._step(i, end)
            if n > 0:
                self._consumed(i, n)
                i += n
                stalls = 0
            elif n == 0:
                break
            else:  # the state changed: decide the same character again
                stalls += 1
                if stalls > 4:  # defensive; never expected
                    self.mode = _NORMAL
                    self.plain = max(self.plain, 1)
        del buf[:i]

    def _consumed(self, i: int, n: int) -> None:
        self.prev = self.buf[i + n - 1][0]
        self.prev_emoji = self.emoji_step
        self.emoji_step = False
        if self.plain:
            self.plain = max(0, self.plain - n)
        if self.link is not None:
            self.link[1] += n
            if self.link[1] > _LINK_MAX:
                self.w.fail_link()
                self.link = None

    def _lit(self, i: int, n: int = 1) -> int:
        for k in range(i, i + n):
            self.w.text(*self.buf[k])
        return n

    def _step(self, i: int, end: int) -> int:
        if self.mode == _URL:
            return self._url(i, end)
        if self.mode == _TARGET:
            return self._target(i)
        ch = self.buf[i][0]
        if ch.isspace():
            self.w.space()
            return 1
        if _dropped(ch):
            return 1
        if is_emoji(ch) or (ch == _ZWJ and self.prev_emoji):
            if not self.prev_emoji:
                self.counts["emoji"] += 1
            self.w.soft()
            self.emoji_step = True
            return 1
        if ch == "`":
            if self.prev != "`":
                self.code = not self.code
                if self.code:
                    self.counts["inline_code"] += 1
            return 1
        if ch == "|":
            if self.prev != "|":
                self.counts["pipe"] += 1
            self.w.space()
            return 1
        code = self.code
        if not code:
            if ch == "<":
                return self._tag(i, end)
            if ch == "[":
                return self._open(i, "[")
            if ch == "]" and self.link is not None:
                return self._close(i, end)
        if not self.plain and ch.isalnum():
            return self._word(i, end)
        if not code:
            if ch in "*_~":
                return self._emphasis(i, end)
            if unicodedata.category(ch)[0] == "P" and ch not in _NO_COLLAPSE:
                return self._punct(i, end)
        return self._lit(i)

    # --- addresses --------------------------------------------------------------------------------

    def _word(self, i: int, end: int) -> int:
        """A run of letters, digits and ``._%+-``: plain text, or the start of a URL or e-mail."""
        buf = self.buf
        n = len(buf)
        j = i
        limit = i + _RUN_MAX + 1
        while j < n and j < limit and _is_run_char(buf[j][0]):
            j += 1
        length = j - i
        head = "".join(item[0] for item in buf[i : i + 5]).lower()
        if length >= 5 and head.startswith("www.") and buf[i + 4][0].isalnum():
            return self._start_url(5, host=True)
        if length > _RUN_MAX:
            return self._plain(length)
        if j == n:
            if end == _CALL_END and length == 4 and head == "www.":
                return 0  # the host may follow in the next part (``www.`` + ``пример.рф``)
            return self._plain(length)
        terminator = buf[j][0]
        run = "".join(item[0] for item in buf[i:j])
        if terminator == "@":
            if j + 1 == n:
                return 0 if end == _CALL_END else self._plain(length)
            if buf[j + 1][0].isalnum() and _valid_local(run):
                return self._start_url(length + 1, host=False)
            return self._plain(length)
        if terminator == ":" and length <= 6:
            low = run.lower()
            if low == "mailto":
                return self._start_url(length + 1, host=False)
            if low in _SCHEMES:
                if j + 2 < n and buf[j + 1][0] == "/" and buf[j + 2][0] == "/":
                    return self._start_url(length + 3, host=False)
        return self._plain(length)

    def _plain(self, length: int) -> int:
        self.plain = length
        return -1

    def _start_url(self, consume: int, host: bool) -> int:
        self.counts["url"] += 1
        self.w.soft()
        self.mode = _URL
        self.depth = 0
        self.host = host
        return consume

    def _url_stop(self, ch: str) -> bool:
        return (
            ch.isspace()
            or ch in _URL_STOP
            or (ch == "]" and self.link is not None)
            or is_emoji(ch)
            or _dropped(ch)
        )

    def _url(self, i: int, end: int) -> int:
        buf = self.buf
        ch = buf[i][0]
        if self._url_stop(ch):
            self.mode = _NORMAL
            return -1
        if ch == "(":
            self.depth += 1
            return 1
        if ch == ")" and self.depth:
            self.depth -= 1
            return 1
        if ch in _URL_TRAIL:
            n = len(buf)
            k = i
            while k < n and buf[k][0] in _URL_TRAIL and not (buf[k][0] == ")" and self.depth):
                k += 1
            if k == n:
                if end == _CALL_END and not self.host and k - i <= _HOLD_MAX:
                    return 0
                self.mode = _NORMAL
                return -1
            if self._url_stop(buf[k][0]):
                self.mode = _NORMAL
                return -1
            return k - i  # more URL follows: the marks belong to it
        if ch.isalnum():
            self.host = True
        return 1

    def _target(self, i: int) -> int:
        ch = self.buf[i][0]
        self.mode_chars += 1
        if ch == "(":
            self.depth += 1
        elif ch == ")":
            if self.depth:
                self.depth -= 1
            else:
                self.mode = _NORMAL
        if self.mode_chars > _TARGET_MAX:
            self.mode = _NORMAL
        return 1

    # --- links and tags ---------------------------------------------------------------------------

    def _open(self, i: int, mark: str) -> int:
        n = len(mark)
        if self.link is not None:  # a bracket inside link text
            self.link[0] += 1
            return self._lit(i, n)
        _, language, serial = self.buf[i]
        self.link = [0, 0]
        self.w.open_link(mark, language, serial)
        return n

    def _close(self, i: int, end: int) -> int:
        link = self.link
        assert link is not None
        if link[0]:
            link[0] -= 1
            return self._lit(i)
        buf = self.buf
        if i + 1 < len(buf) and buf[i + 1][0] == "(":
            self.w.commit_link()
            self.link = None
            self.counts["link"] += 1
            self.mode = _TARGET
            self.depth = 0
            self.mode_chars = 0
            return 2
        # At the end of a part the next character is white space or a letter, never "(".
        self.w.fail_link()
        self.link = None
        return self._lit(i)

    def _tag(self, i: int, end: int) -> int:
        found = self._scan_tag(i, end)
        if found is None:
            return 0
        length, kind = found
        if not length:
            return self._lit(i)
        self.counts[kind] += 1
        self.w.soft()
        return length

    def _scan_tag(self, i: int, end: int) -> tuple[int, str] | None:
        """(length, kind) of an HTML tag or autolink at ``i``; (0, "") if none; None: undecided."""
        buf = self.buf
        n = len(buf)
        undecided = None if end == _CALL_END else (0, "")
        j = i + 1
        k = j
        while k < n and k - i <= _TAG_MAX:
            c = buf[k][0]
            if c.isspace() or c in "<>":
                break
            k += 1
        if k - i > _TAG_MAX:
            return 0, ""
        if k == n:
            return undecided
        if buf[k][0] == ">" and k > j and _AUTOLINK.fullmatch("".join(item[0] for item in buf[j:k])):
            return k + 1 - i, "url"
        if buf[j][0] == "/":
            j += 1
        start = j
        while j < n and buf[j][0].isascii() and buf[j][0].isalnum():
            j += 1
        name = "".join(item[0] for item in buf[start:j])
        if not name or not name[0].isalpha():
            return 0, ""
        if j == n:
            return undecided
        if not _is_element(name):
            return 0, ""
        c = buf[j][0]
        if c == ">":
            return j + 1 - i, "html"
        if not (c.isspace() or c == "/"):
            return 0, ""
        quote = ""
        while j < n:
            c = buf[j][0]
            if quote:
                if c == quote:
                    quote = ""
            elif c in "\"'":
                quote = c
            elif c == ">":
                return j + 1 - i, "html"
            elif c == "<":
                return 0, ""
            j += 1
            if j - i > _TAG_MAX:
                return 0, ""
        return undecided

    # --- emphasis and punctuation -----------------------------------------------------------------

    def _emphasis(self, i: int, end: int) -> int:
        buf = self.buf
        n = len(buf)
        ch = buf[i][0]
        k = i
        while k < n and buf[k][0] == ch:
            k += 1
        run = k - i
        if ch == "~" and run == 1:
            return self._lit(i)  # "~5 km"
        if k == n:
            if end == _CALL_END and run <= _HOLD_MAX:
                return 0
            after = _WS
        else:
            after = _cls(buf[k][0])
        before = _cls(self.prev)
        if before == _WORD and after == _WORD:
            return self._lit(i, run)  # inside a word
        left = after != _WS and (after != _PUNCT or before != _WORD)
        right = before != _WS and (before != _PUNCT or after != _WORD)
        if left or right:
            self.counts["emphasis"] += 1
            return run
        if ch == "~":
            return self._lit(i, run)
        if run > 1:
            self.counts["punctuation"] += 1
        self._lit(i)
        return run

    def _punct(self, i: int, end: int) -> int:
        buf = self.buf
        n = len(buf)
        ch, language, serial = buf[i]
        k = i
        while k < n and buf[k][0] == ch:
            k += 1
        run = k - i
        if ch == "!" and k < n and buf[k][0] == "[":
            if run == 1:
                return self._open(i, "![")
            run -= 1  # the last "!" opens the image
            after_digit = False
        elif k == n:
            if end == _CALL_END and 1 < run <= _HOLD_MAX and self.prev.isdigit():
                return 0  # "1.." + "5" would be a range
            after_digit = False
        else:
            after_digit = buf[k][0].isdigit()
        if run == 1 or (after_digit and self.prev.isdigit()):
            return self._lit(i, run)
        self.counts["punctuation"] += 1
        self.w.text("…" if ch == "." and run >= 3 else ch, language, serial)
        return run


# --- the cleaner ----------------------------------------------------------------------------------


class SpeechTextCleaner:
    """One per request; not thread-safe; never raises on any input (see the module docstring)."""

    _strict = False  # tests set it so that an internal error raises instead of falling back

    def __init__(self) -> None:
        self._counts: dict[str, int] = dict.fromkeys(KINDS, 0)
        self._start()

    def _start(self) -> None:
        self._w = _Writer()
        self._inline = _Inline(self._w, self._counts)
        self._serial = 0
        self._sid: int | None = None
        self._after_cr = False
        self._fence: tuple[str, int] | None = None  # (character, length) inside a code block
        self._table = False
        self._parts: deque[tuple[int, bool]] = deque()  # (serial, had more than white space), in order
        self._new_line()

    def _new_line(self) -> None:
        self._line_start = True
        self._skip = False
        self._pfx: list[_Item] = []
        self._pfx_rule = True  # only rule marks and white space so far
        self._pfx_marks = 0
        self._pfx_first = ""
        self._chain = False  # after a quote or bullet mark on this line
        self._bullet = False  # right after a bullet: a task box may follow
        self._quoted = False

    # --- public -----------------------------------------------------------------------------------

    @property
    def counts(self) -> Mapping[str, int]:
        """Changes per kind of section 6.15, for the log record of the request (RUN-7)."""
        return MappingProxyType(dict(self._counts))

    def clean(self, text: str, language: str | None, sentence_id: int | None = None) -> list[Speak | Note]:
        """Clean one ``result.say`` part. Pass its ``sentence_id``: a change counts as a space."""
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        try:
            return self._clean(text, language, sentence_id)
        except Exception as exc:
            return self._failed(exc, text, language)

    def finish(self) -> list[Speak | Note]:
        """The request's text ended: decide what is still held back, as if a line break followed."""
        try:
            self._w.out = []
            self._end_line()
            self._finish_parts(final=True)
            return self._collect()
        except Exception as exc:
            return self._failed(exc, "", None)

    # --- internals --------------------------------------------------------------------------------

    def _failed(self, exc: Exception, text: str, language: str | None) -> list[Speak | Note]:
        if self._strict:
            raise exc
        log.error("speech-text cleaner failed (%s); the part is spoken uncleaned", type(exc).__name__)
        self._start()
        words = " ".join(text.split())
        return [Speak(words, language)] if words else []

    def _clean(self, text: str, language: str | None, sentence_id: int | None) -> list[Speak | Note]:
        self._serial += 1
        serial = self._serial
        self._w.out = []
        if sentence_id is not None:
            if self._sid is not None and sentence_id != self._sid:
                self._put_char(" ", language, serial)  # the space the segmenter dropped
            self._sid = sentence_id
        content = False
        for ch in text:
            if ch == "\n" and self._after_cr:
                self._after_cr = False
                continue
            self._after_cr = ch == "\r"
            if not content and not ch.isspace():
                content = True
            self._put_char(ch, language, serial)
        self._parts.append((serial, content))
        if self._line_start and self._pfx:
            self._classify(_CALL_END)
        self._inline.run(_CALL_END)
        self._finish_parts(final=False)
        return self._collect()

    def _put_char(self, ch: str, language: str | None, serial: int) -> None:
        if ch in _LINE_BREAKS:
            self._end_line()
            self._w.space()
            return
        if self._skip:
            return
        if not self._line_start:
            self._inline.buf.append((ch, language, serial))
            return
        self._pfx.append((ch, language, serial))
        if ch.isspace():
            pass
        elif ch in _RULE_MARKS:
            self._pfx_marks += 1
            self._pfx_first = self._pfx_first or ch
        else:
            self._pfx_rule = False
            self._pfx_first = self._pfx_first or ch
        self._classify(_MORE)

    def _end_line(self) -> None:
        if self._line_start:
            self._classify(_LINE_END)
        self._inline.end_line()
        self._new_line()

    def _finish_parts(self, final: bool) -> None:
        """Count ``empty`` for parts all of whose characters are decided."""
        held: list[int] = []
        if not final:  # each buffer holds characters in order, so its first one is its earliest
            for buf in (self._pfx, self._inline.buf):
                if buf:
                    held.append(buf[0][2])
            link = self._w.first_held()
            if link is not None:
                held.append(link)
        first_held = min(held) if held else None
        spoke = self._w.spoke
        parts = self._parts
        while parts and (first_held is None or parts[0][0] < first_held):
            serial, content = parts.popleft()
            if content and serial not in spoke:
                self._counts["empty"] += 1
            spoke.discard(serial)

    def _collect(self) -> list[Speak | Note]:
        items: list[Speak | Note] = []
        chars: list[str] = []
        current: str | None = None

        def flush() -> None:
            text = "".join(chars).strip()
            if text:
                items.append(Speak(text, current))
            chars.clear()

        for entry in self._w.out:
            if isinstance(entry, Note):
                flush()
                items.append(entry)
                continue
            ch, language = entry
            if chars and language != current:
                flush()
            current = language
            chars.append(ch)
        flush()
        self._w.out = []
        return items

    # --- line rules -------------------------------------------------------------------------------

    def _classify(self, end: int) -> None:
        """Decide the line-start marks collected in ``_pfx``; wait while undecided (end 0)."""
        if self._fence is not None:
            self._classify_code(end)
            return
        if not self._chain and self._pfx_rule and end != _LINE_END and self._pfx_first != "|":
            return  # a rule line, a bullet or indentation so far: wait for more
        if len(self._pfx) > _PFX_MAX:
            end = _LINE_END
        while self._line_start:
            pfx = self._pfx
            k = 0
            while k < len(pfx) and pfx[k][0].isspace():
                k += 1
            if k == len(pfx):
                if end == _LINE_END:
                    if not self._chain:
                        self._table = False  # a blank line ends a table
                    pfx.clear()
                return
            c = pfx[k][0]
            if not self._chain:
                if self._table:
                    if c == "|":
                        self._skip_line()
                        return
                    self._table = False
                if c in "`~":
                    r = _run_length(pfx, k)
                    if k + r == len(pfx) and end == _MORE:
                        return
                    if r >= 3:
                        self._open_block("code_block", pfx[k][1])
                        self._fence = (c, r)
                        self._skip_line()
                        return
                    self._to_inline(0)
                    return
                if c == "|":
                    self._open_block("table", pfx[k][1])
                    self._table = True
                    self._skip_line()
                    return
                if self._pfx_rule:
                    if end != _LINE_END:
                        return
                    if self._pfx_marks >= 3:
                        self._counts["rule"] += 1
                        pfx.clear()
                        return
            if c == "#":
                r = _run_length(pfx, k)
                if k + r == len(pfx) and r <= 6:
                    if end != _LINE_END:
                        return  # "##" + white space is a heading, "##" + letter is not
                    self._counts["heading"] += 1  # an empty heading
                    pfx.clear()
                    return
                if r <= 6 and pfx[k + r][0].isspace():
                    self._counts["heading"] += 1
                    self._to_inline(k + r)
                    return
                self._to_inline(0)
                return
            if c == ">":
                if not self._quoted:
                    self._counts["quote"] += 1
                    self._quoted = True
                self._consume(k + 1)
                self._bullet = False
                continue
            if c in _BULLETS:
                if k + 1 == len(pfx):
                    if end != _LINE_END:
                        return  # "-" + white space is a bullet, "-" + letter is not
                elif pfx[k + 1][0].isspace():
                    self._counts["list"] += 1
                    self._consume(k + 1)
                    self._bullet = True
                    continue
                self._to_inline(0)
                return
            if "0" <= c <= "9":
                p = k
                while p < len(pfx) and "0" <= pfx[p][0] <= "9":
                    p += 1
                if p == len(pfx):
                    if end == _MORE and p - k <= 9:
                        return  # more digits, "." or ")" may follow
                elif p - k <= 9 and pfx[p][0] in ".)":
                    if p + 1 == len(pfx):
                        if end != _LINE_END:
                            return  # "1." + white space is a list item, "1." + letter is not
                        self._counts["list"] += 1
                    elif pfx[p + 1][0].isspace():
                        self._counts["list"] += 1
                self._to_inline(0)
                return  # the number is kept, so steps keep their order
            if c == "[" and self._bullet:
                box = "".join(item[0] for item in pfx[k : k + 4])
                if len(box) >= 3 and box[1] in " xX" and box[2] == "]":
                    if len(box) == 4 and box[3].isspace():
                        self._consume(k + 3)
                        self._bullet = False
                        continue
                    if len(box) == 3:
                        if end != _LINE_END:
                            return
                        pfx.clear()  # an empty task item
                        return
                elif len(box) < 3 and end != _LINE_END and _task_box_prefix(box):
                    return
            self._to_inline(0)
            return

    def _classify_code(self, end: int) -> None:
        pfx = self._pfx
        k = 0
        while k < len(pfx) and pfx[k][0].isspace():
            k += 1
        if k == len(pfx):
            if end == _LINE_END:
                pfx.clear()
            elif len(pfx) > _PFX_MAX:
                self._skip_line()
            return
        assert self._fence is not None
        fence, length = self._fence
        if pfx[k][0] != fence:
            self._skip_line()
            return
        r = _run_length(pfx, k)
        if r >= length:
            self._fence = None
            self._skip_line()
            return
        if k + r == len(pfx) and end == _MORE:
            return
        self._skip_line()

    def _open_block(self, kind: str, line_language: str | None) -> None:
        self._counts[kind] += 1
        w = self._w
        if w.since_note:
            letters = w.letters
            w.note(max(letters, key=letters.__getitem__) if letters else line_language)

    def _skip_line(self) -> None:
        self._pfx.clear()
        self._skip = True
        self._line_start = False

    def _consume(self, n: int) -> None:
        del self._pfx[:n]
        self._chain = True

    def _to_inline(self, n: int) -> None:
        self._inline.buf.extend(self._pfx[n:])
        self._pfx.clear()
        self._line_start = False


def _run_length(items: list[_Item], k: int) -> int:
    ch = items[k][0]
    j = k
    while j < len(items) and items[j][0] == ch:
        j += 1
    return j - k


def _task_box_prefix(box: str) -> bool:
    """True while ``box`` can still become ``[ ]``, ``[x]`` or ``[X]`` followed by white space."""
    if not box.startswith("["):
        return False
    if len(box) >= 2 and box[1] not in " xX":
        return False
    return not (len(box) >= 3 and box[2] != "]")


def clean_text(text: str, language: str | None = None) -> str:
    """Clean a whole text on its own (a standard response): the spoken text, notes dropped."""
    cleaner = SpeechTextCleaner()
    items = cleaner.clean(text, language) + cleaner.finish()
    return " ".join(item.text for item in items if isinstance(item, Speak))
