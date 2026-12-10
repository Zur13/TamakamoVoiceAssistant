# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``vosk`` (kind ``command_recognizer``, D13): a command phrase from a closed list.

The Vosk model of the command language stays loaded; ``set_phrases`` rebuilds only the grammar and the
recogniser (milliseconds). The grammar holds the phrases, ``[unk]`` copies and the trap words (CMD-24):
``unk_copies`` (at least 4) copies of ``[unk]`` per phrase, so speech outside the list goes to ``[unk]``
more readily, and frequent words of the language that absorb foreign speech. A phrase with a word outside
the vocabulary is left out of the grammar, because Vosk silently drops such words and the rest of the
phrase would stand for it (CMD-3 refuses such phrases anyway).

Command decision (section 6.5), ported from the prototype:

- never on a partial result: the grammar shows the whole phrase while its last word still sounds;
- a candidate is probed once it has stayed in the partial result for ``stable_s`` (about 0.5 s), once
  other words follow it, or at once when Vosk marks an endpoint;
- the probe takes the final result with word times and confidences; the last word must have ended at
  least ``min_tail_s`` before the end of the audio heard so far, unless other words follow it;
- whole-phrase match: all words of a phrase, in order and adjacent; ``[unk]`` and trap words around it
  are ignored (the wake phrase's tail before, data after);
- confidence (mean over the phrase's words) at least ``confidence.single_word`` (0.95) for a phrase of
  one word or of fewer than five letters, ``confidence.other`` (0.8) for the rest;
- a rejected probe resets the recogniser; it is fed the whole window again, so nothing is lost.

``feed`` returns only accepted phrases; a rejected endpoint keeps the window open. ``finish`` returns the
accepted phrase, or ``CommandResult(phrase=None, heard, confidence)``; after a decision it returns that
decision again. ``CommandResult.phrase`` is the phrase as given to ``set_phrases``; ``end`` the position
where its last word ended. Word times count from the window start given to ``start``.
"""

import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import vosk

from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.input import SAMPLE_RATE, CommandResult
from tamakamo.input.phrases import is_single_word, normalize

log = logging.getLogger(__name__)

UNK = "[unk]"
MIN_UNK_COPIES = 4
RETRY_S = 0.1
"""After a probe rejected because the last word still sounded: retry no sooner than this."""

DESCRIPTOR = ProviderDescriptor(
    id="vosk",
    kind="command_recognizer",
    api=1,
    title="Vosk with a grammar",
    settings=(
        SettingSpec("unk_copies", "number", "[unk] copies per phrase (at least 4)", default=MIN_UNK_COPIES, advanced=True),
        SettingSpec(
            "confidence",
            "group",
            "Minimum confidence",
            advanced=True,
            settings=(
                SettingSpec("single_word", "number", "Single-word phrases", default=0.95),
                SettingSpec("other", "number", "Other phrases", default=0.8),
            ),
        ),
        SettingSpec("stable_s", "number", "Phrase hold in the partial result, seconds", default=0.48, advanced=True),
        SettingSpec("min_tail_s", "number", "Audio after the last word, seconds", default=0.04, advanced=True),
    ),
    requires_components=("command_recognizer",),
)


def find_model(model_dir: Path) -> Path:
    """The Vosk model root (the folder holding ``am/final.mdl``) inside a component folder."""
    found = sorted(model_dir.rglob("am/final.mdl")) if model_dir.is_dir() else []
    if not found:
        raise ProviderError("no_model", "am/final.mdl not found")
    return found[0].parent.parent


@dataclass(frozen=True, slots=True)
class GrammarPhrase:
    """A phrase of the grammar: as given to ``set_phrases``, its normalised words, and whether the strict
    single-word confidence applies."""

    original: str
    words: tuple[str, ...]
    strict: bool


@dataclass(frozen=True, slots=True)
class Grammar:
    phrases: tuple[GrammarPhrase, ...]
    entries: tuple[str, ...]
    """Grammar lines for Vosk: phrases, ``[unk]`` copies, trap words."""
    left_out: int
    """Phrases left out for a word outside the vocabulary."""


@dataclass(frozen=True, slots=True)
class _Match:
    phrase: GrammarPhrase
    first: int
    last: int


def build_grammar(phrases: list[str], trap_words: list[str], known: Callable[[str], bool], unk_copies: int) -> Grammar:
    """Phrases with every word in the vocabulary, ``unk_copies`` (at least 4) ``[unk]`` per phrase, trap
    words in the vocabulary that are not themselves a single-word phrase (CMD-24)."""
    copies = max(MIN_UNK_COPIES, int(unk_copies))
    usable: list[GrammarPhrase] = []
    seen: set[tuple[str, ...]] = set()
    left_out = 0
    for original in phrases:
        words = tuple(normalize(original).split())
        if not words or words in seen:
            continue
        if not all(known(w) for w in words):
            left_out += 1
            continue
        seen.add(words)
        usable.append(GrammarPhrase(original, words, is_single_word(original)))
    single = {p.words[0] for p in usable if len(p.words) == 1}
    traps: list[str] = []
    for trap in trap_words:
        for word in normalize(trap).split():
            if word not in single and word not in traps and known(word):
                traps.append(word)
    entries = [" ".join(p.words) for p in usable]
    entries += [UNK] * (copies * max(1, len(usable)))
    entries += traps
    return Grammar(tuple(usable), tuple(entries), left_out)


def _find(phrases: Sequence[GrammarPhrase], heard: list[str]) -> list[_Match]:
    """Every whole, adjacent occurrence of a phrase; longer phrases first, then earlier ones."""
    found: list[_Match] = []
    for phrase in phrases:
        n = len(phrase.words)
        for first in range(0, len(heard) - n + 1):
            if tuple(heard[first : first + n]) == phrase.words:
                found.append(_Match(phrase, first, first + n - 1))
    found.sort(key=lambda m: (-len(m.phrase.words), m.first))
    return found


def _norm_word(word: str) -> str:
    return UNK if word == UNK else normalize(word)


@dataclass(frozen=True, slots=True)
class Guard:
    """CMD-24 thresholds and the tail rule of section 6.5."""

    single_word: float = 0.95
    other: float = 0.8
    min_tail: int = int(0.04 * SAMPLE_RATE)


def judge(
    phrases: Sequence[GrammarPhrase],
    words: list[dict[str, Any]],
    *,
    start: int,
    heard_until: int,
    guard: Guard,
    tail_check: bool,
) -> tuple[CommandResult | None, bool]:
    """Decide on Vosk's final words (``word``, ``start``, ``end`` in seconds from ``start``, ``conf``).

    Returns the accepted phrase, if any, and whether a match was refused only because its last word ended
    less than ``guard.min_tail`` before ``heard_until`` with nothing after it (it may still sound).
    """
    heard = [_norm_word(str(w.get("word", ""))) for w in words]
    sounding = False
    for match in _find(phrases, heard):
        part = words[match.first : match.last + 1]
        confidence = float(np.mean([float(w.get("conf", 0.0)) for w in part]))
        if confidence < (guard.single_word if match.phrase.strict else guard.other):
            continue
        end = start + int(round(float(part[-1].get("end", 0.0)) * SAMPLE_RATE))
        trailing = match.last < len(heard) - 1
        if tail_check and not trailing and heard_until - end < guard.min_tail:
            sounding = True
            continue
        text = " ".join(str(w.get("word", "")) for w in words)
        return CommandResult(match.phrase.original, text, round(confidence, 4), end), False
    return None, sounding


class VoskCommandRecognizer:
    """``CommandRecognizer``; thread-safe."""

    def __init__(
        self,
        model_dir: Path,
        *,
        unk_copies: int = MIN_UNK_COPIES,
        single_word_confidence: float = 0.95,
        other_confidence: float = 0.8,
        stable_s: float = 0.48,
        min_tail_s: float = 0.04,
    ) -> None:
        vosk.SetLogLevel(-1)
        root = find_model(Path(model_dir))
        try:
            self._model = vosk.Model(str(root))
        except Exception as exc:  # noqa: BLE001 - vosk raises a bare Exception on a bad model
            raise ProviderError("invalid_model", type(exc).__name__) from exc
        self.unk_copies = max(MIN_UNK_COPIES, int(unk_copies))
        self.guard = Guard(float(single_word_confidence), float(other_confidence), int(min_tail_s * SAMPLE_RATE))
        self._stable = int(stable_s * SAMPLE_RATE)
        self._retry = int(RETRY_S * SAMPLE_RATE)
        self._lock = threading.RLock()
        self._grammar = build_grammar([], [], self._known, self.unk_copies)
        self._grammar_json = json.dumps(list(self._grammar.entries), ensure_ascii=False)
        self._start = 0
        self.start(0)

    # --- vocabulary and grammar ------------------------------------------------------------------

    def _known(self, word: str) -> bool:
        return word == UNK or self._model.vosk_model_find_word(word) >= 0

    def unknown_words(self, words: list[str]) -> list[str]:
        """Words outside the model vocabulary, normalised (lower case, «ё» kept), in order, once each."""
        unknown: dict[str, None] = {}
        with self._lock:
            for word in words:
                for part in normalize(word).split():
                    if not self._known(part):
                        unknown[part] = None
        return list(unknown)

    def set_phrases(self, phrases: list[str], trap_words: list[str]) -> None:
        """New grammar; the model stays loaded. Opens a fresh window at the current start position."""
        with self._lock:
            grammar = build_grammar(list(phrases), list(trap_words), self._known, self.unk_copies)
            # ensure_ascii=False is required: the Vosk grammar parser does not read \uXXXX escapes.
            self._grammar_json = json.dumps(list(grammar.entries), ensure_ascii=False)
            self._grammar = grammar
            traps = len(grammar.entries) - len(grammar.phrases) - self.unk_copies * max(1, len(grammar.phrases))
            log.info("vosk grammar: %d phrases (%d left out), %d trap words", len(grammar.phrases), grammar.left_out, traps)
            self.start(self._start)

    @property
    def phrases(self) -> tuple[GrammarPhrase, ...]:
        """Phrases of the current grammar."""
        return self._grammar.phrases

    # --- command window --------------------------------------------------------------------------

    def _recognizer(self) -> Any:
        recognizer = vosk.KaldiRecognizer(self._model, SAMPLE_RATE, self._grammar_json)
        recognizer.SetWords(True)
        return recognizer

    def start(self, position: int) -> None:
        with self._lock:
            # A new recogniser per window: word times continue across FinalResult() and Reset().
            self._rec = self._recognizer()
            self._start = int(position)
            self._open = True
            self._decided: CommandResult | None = None
            self._audio: list[bytes] = []
            self._fed = 0
            self._words: list[dict[str, Any]] = []
            self._partial = ""
            self._candidate: tuple[str, int] | None = None
            self._held = 0
            self._rejected: tuple[tuple[str, int], int, int] | None = None

    def partial(self) -> str:
        with self._lock:
            done = " ".join(str(w.get("word", "")) for w in self._words)
            return " ".join(t for t in (done, self._partial) if t)

    def feed(self, frame: np.ndarray) -> CommandResult | None:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        with self._lock:
            if not self._open or self._decided is not None or samples.size == 0:
                return None
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            self._audio.append(pcm)
            self._fed += samples.size
            if self._rec.AcceptWaveform(pcm):  # Vosk heard an endpoint
                self._words += json.loads(self._rec.Result()).get("result", [])
                self._partial = ""
                self._candidate, self._held = None, 0
                result, _ = self._judge(self._words, tail_check=False)
                self._decided = result
                return result

            self._partial = json.loads(self._rec.PartialResult()).get("partial", "")
            done = len(self._words)
            heard = [_norm_word(str(w.get("word", ""))) for w in self._words] + [_norm_word(w) for w in self._partial.split()]
            # Matches inside finished segments were judged at their endpoint; only the open segment counts.
            matches = [m for m in _find(self._grammar.phrases, heard) if m.last >= done]
            if not matches:
                self._candidate, self._held = None, 0
                return None
            best = matches[0]
            key = (" ".join(best.phrase.words), best.first)
            if key != self._candidate:
                self._candidate, self._held = key, 0
            self._held += samples.size
            moved_on = best.last < len(heard) - 1  # anything after the phrase, even [unk]: it has ended
            if self._held < self._stable and not moved_on:
                return None
            if self._rejected is not None:
                rejected_key, at, wait = self._rejected
                if rejected_key == key and self._fed - at < wait:
                    return None
            return self._probe(key, moved_on)

    def _probe(self, key: tuple[str, int], moved_on: bool) -> CommandResult | None:
        """Close the segment for word times and confidences; on rejection, rebuild and replay the window."""
        final = json.loads(self._rec.FinalResult()).get("result", [])
        words = self._words + final
        result, sounding = self._judge(words, tail_check=not moved_on)
        if result is not None:
            self._words, self._partial = words, ""
            self._decided = result
            return result
        # Still sounding: retry soon. Refused by the guard: only after as much new audio as a hold,
        # because the same audio gives the same answer and every probe replays the whole window.
        self._rejected = (key, self._fed, self._retry if sounding else self._stable)
        if not sounding:
            self._candidate, self._held = None, 0
        self._rec, self._words, self._partial = self._recognizer(), [], ""
        for pcm in self._audio:
            if self._rec.AcceptWaveform(pcm):
                self._words += json.loads(self._rec.Result()).get("result", [])
        return None

    def _judge(self, words: list[dict[str, Any]], tail_check: bool) -> tuple[CommandResult | None, bool]:
        return judge(
            self._grammar.phrases,
            words,
            start=self._start,
            heard_until=self._start + self._fed,
            guard=self.guard,
            tail_check=tail_check,
        )

    def finish(self) -> CommandResult | None:
        with self._lock:
            if not self._open:
                return None
            self._open = False
            if self._decided is not None:
                return self._decided
            words = self._words + json.loads(self._rec.FinalResult()).get("result", [])
            self._words, self._partial = words, ""
            result, _ = self._judge(words, tail_check=False)
            if result is not None:
                self._decided = result
                return result
            text = " ".join(str(w.get("word", "")) for w in words)
            known = [float(w.get("conf", 0.0)) for w in words if w.get("word") != UNK]
            return CommandResult(None, text, round(float(np.mean(known)), 4) if known else 0.0)


def create(settings: Mapping[str, Any], model_dir: Path) -> VoskCommandRecognizer:
    """Factory; ``model_dir``: the command language's ``command_recognizer`` component folder.

    The guard values (``unk_copies``, ``confidence``) mirror the pipeline's ``command_guard`` settings; the
    composition root passes those here, and the trap words through ``set_phrases``.
    """
    confidence = settings.get("confidence") or {}
    return VoskCommandRecognizer(
        Path(model_dir),
        unk_copies=int(settings.get("unk_copies", MIN_UNK_COPIES)),
        single_word_confidence=float(confidence.get("single_word", 0.95)),
        other_confidence=float(confidence.get("other", 0.8)),
        stable_s=float(settings.get("stable_s", 0.48)),
        min_tail_s=float(settings.get("min_tail_s", 0.04)),
    )
