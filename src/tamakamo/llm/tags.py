# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``TagParser``: splits a streamed answer by language tags into (language, text) pieces (D22, LNG-7,
LNG-13, architecture 5.4 "TagParser rules").

The tag format ``<code>...</code>`` is private to this parser and the service prompt; tags never reach
the output (rule 7). Rules, as implemented:

1. A word is a run of letters of one script, combining marks included ("USB-кабель" gives "USB" and
   "кабель"). A word inside a fragment whose language writes its script gets that language. Any other
   word gets a voice by LNG-13, decided at its first letter: the answer language if it writes the
   script; else the command's default for the script; else the latest tag of that script earlier in
   the answer; else the global default; else the first output language of the script; else None
   (shown, not spoken, counted). Text without letters joins the preceding word of the same fragment;
   at the start of the answer or of a fragment it is held and joins the following word. Held text of
   a tagged fragment that ends without a word takes the fragment's language; held text left at the end
   of the answer takes the language of the last output, else the answer language.
2. An opening tag of an allowed language starts a fragment, the matching closing tag ends it. No
   nesting: an opening tag inside a fragment starts a new fragment.
3. Unpaired, extra and unknown tags are dropped, their text kept; a fragment open at the end closes.
4. Characters from ``<`` are buffered until it is clear whether they form a tag, never longer than the
   longest valid tag; nothing is lost.
5. Scripts come from ``tamakamo.core.languages`` (CLDR likely scripts, multi-script codes expanded).
6. Output is ``LlmDelta(text, language)``; adjacent output of one language within one call is joined.
8. Violations are counted in ``violations`` (codes only, never text).
9. Streaming gives the same result as parsing the complete answer: every decision depends only on the
   characters before it, so the split into deltas changes only how output is chunked.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from tamakamo.contracts.common import Segment
from tamakamo.contracts.llm import LlmDelta
from tamakamo.core.languages import is_word_mark, language_scripts, letter_script, primary_subtag
from tamakamo.llm.prompt import tag_codes

_TAG = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9_-]*)>")
_TAG_PREFIX = re.compile(r"</?(?:[A-Za-z][A-Za-z0-9_-]*)?")

# Violation codes (rule 8).
UNKNOWN_TAG = "unknown_tag"  # a tag of a language outside the output profile, or no language at all
UNPAIRED_TAG = "unpaired_tag"  # a closing tag without its opening tag
NESTED_TAG = "nested_tag"  # an opening tag inside an open fragment
UNCLOSED_FRAGMENT = "unclosed_fragment"  # a fragment still open at the end
UNTAGGED_WORD = "untagged_word"  # a word outside any fragment
SCRIPT_MISMATCH = "script_mismatch"  # a word inside a fragment of a language of another script
NO_VOICE = "no_voice"  # a word no output language can speak (shown, not spoken)


class TagParser:
    """Streaming parser of one answer. Not thread-safe; one instance per answer."""

    def __init__(
        self,
        allowed_languages: Iterable[str],
        answer_language: str,
        command_script_voices: Mapping[str, str] | None = None,
        global_script_voices: Mapping[str, str] | None = None,
    ) -> None:
        self._answer = primary_subtag(answer_language)
        self._allowed = tuple(dict.fromkeys(primary_subtag(c) for c in allowed_languages if c))
        self._valid = frozenset(tag_codes(self._allowed, self._answer))
        self._command_voices = {k.lower(): primary_subtag(v) for k, v in (command_script_voices or {}).items() if v}
        self._global_voices = {k.lower(): primary_subtag(v) for k, v in (global_script_voices or {}).items() if v}
        self._max_tag = max(len(f"</{code}>") for code in self._valid)
        self.violations: Counter[str] = Counter()
        # stream state
        self._tag: str | None = None  # buffered text from "<"
        self._fragment: str | None = None  # language of the open fragment
        self._last_tag: dict[str, str] = {}  # script -> language of the latest tag writing it
        self._word: tuple[str, str | None] | None = None  # (script, language) of the word in progress
        self._fragment_has_word = False
        self._fragment_word_language: str | None = None  # language of the latest word of the fragment
        self._held = ""
        self._last_language: str | None = None
        self._emitted = False
        self._out: list[LlmDelta] = []
        self._finished = False

    # --- public ---------------------------------------------------------------------------------

    def feed(self, text: str) -> list[LlmDelta]:
        """Parse the next piece of the answer; returns the output it decides."""
        if self._finished:
            raise RuntimeError("feed after finish")
        self._scan(text)
        return self._take()

    def finish(self) -> list[LlmDelta]:
        """End of the answer: flush buffered characters and held text."""
        if self._finished:
            return []
        self._finished = True
        while self._tag is not None:
            buffered, self._tag = self._tag, None
            self._text_char(buffered[0])
            self._scan(buffered[1:])
        self._word = None
        if self._fragment is not None:
            self.violations[UNCLOSED_FRAGMENT] += 1
        if self._held:
            if self._fragment is not None and not self._fragment_has_word:
                language: str | None = self._fragment
            elif self._emitted:
                language = self._last_language
            else:
                language = self._answer
            self._emit(language, self._held)
            self._held = ""
        self._fragment = None
        return self._take()

    def parse(self, text: str) -> list[LlmDelta]:
        """A complete answer at once."""
        return self.feed(text) + self.finish()

    # --- scanning -------------------------------------------------------------------------------

    def _scan(self, text: str) -> None:
        pending, index = text, 0
        while index < len(pending):
            ch = pending[index]
            index += 1
            if self._tag is not None:
                self._tag += ch
                rest = self._resolve_tag()
                if rest is not None:  # no tag: scan the buffered characters again
                    pending, index = rest + pending[index:], 0
            elif ch == "<":
                self._tag = ch
            else:
                self._text_char(ch)

    def _resolve_tag(self) -> str | None:
        """Decide the buffered ``<...``. Returns characters to scan again when it is no tag."""
        buffered = self._tag
        assert buffered is not None
        m = _TAG.fullmatch(buffered)
        if m is not None:
            self._tag = None
            self._on_tag(m.group(1) == "/", m.group(2).lower())
            return None
        if len(buffered) < self._max_tag and _TAG_PREFIX.fullmatch(buffered):
            return None  # may still become a tag
        self._tag = None
        self._text_char("<")
        return buffered[1:]

    def _on_tag(self, closing: bool, code: str) -> None:
        if code not in self._valid:
            self.violations[UNKNOWN_TAG] += 1
            return
        if closing:
            if self._fragment == code:
                self._end_fragment()
                self._fragment = None
            else:
                self.violations[UNPAIRED_TAG] += 1
            return
        if self._fragment is not None:
            self.violations[NESTED_TAG] += 1
        self._end_fragment()
        self._fragment = code
        for script in language_scripts(code):
            self._last_tag[script] = code

    def _end_fragment(self) -> None:
        self._word = None
        if self._held and self._fragment is not None and not self._fragment_has_word:
            self._emit(self._fragment, self._held)
            self._held = ""
        self._fragment_has_word = False
        self._fragment_word_language = None

    def _text_char(self, ch: str) -> None:
        script = letter_script(ch)
        if script is not None:
            if self._word is not None and self._word[0] == script:
                self._emit(self._word[1], ch)
                return
            language = self._decide(script)
            self._word = (script, language)
            self._fragment_has_word = True
            self._fragment_word_language = language
            if self._held:
                self._emit(language, self._held)
                self._held = ""
            self._emit(language, ch)
            return
        if self._word is not None and is_word_mark(ch):
            self._emit(self._word[1], ch)
            return
        self._word = None
        if self._fragment_has_word:
            self._emit(self._fragment_word_language, ch)
        else:
            self._held += ch

    def _decide(self, script: str) -> str | None:
        """The voice of a word of ``script`` starting now (rule 1, LNG-13)."""
        fragment = self._fragment
        if fragment is not None:
            if script in language_scripts(fragment):
                return fragment
            self.violations[SCRIPT_MISMATCH] += 1
        else:
            self.violations[UNTAGGED_WORD] += 1
        if script in language_scripts(self._answer):
            return self._answer
        voice = self._command_voices.get(script)
        if voice is not None and self._speaks(voice, script):
            return voice
        voice = self._last_tag.get(script)
        if voice is not None:
            return voice
        voice = self._global_voices.get(script)
        if voice is not None and self._speaks(voice, script):
            return voice
        for language in self._allowed:
            if script in language_scripts(language):
                return language
        self.violations[NO_VOICE] += 1
        return None

    def _speaks(self, language: str, script: str) -> bool:
        """A per-script default counts only if it is an output language writing that script."""
        return language in self._allowed and script in language_scripts(language)

    # --- output ---------------------------------------------------------------------------------

    def _emit(self, language: str | None, text: str) -> None:
        if not text:
            return
        self._emitted = True
        self._last_language = language
        if self._out and self._out[-1].language == language:
            self._out[-1] = LlmDelta(self._out[-1].text + text, language)
        else:
            self._out.append(LlmDelta(text, language))

    def _take(self) -> list[LlmDelta]:
        out, self._out = self._out, []
        return out


def join_deltas(deltas: Iterable[LlmDelta]) -> list[Segment]:
    """Output of one answer as segments, adjacent pieces of one language joined."""
    out: list[Segment] = []
    for delta in deltas:
        if not delta.text:
            continue
        if out and out[-1].language == delta.language:
            out[-1] = Segment(delta.language, out[-1].text + delta.text)
        else:
            out.append(Segment(delta.language, delta.text))
    return out
