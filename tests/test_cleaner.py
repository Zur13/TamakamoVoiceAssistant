# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech-text cleaner (architecture 6.15, RUN-14): rules, languages, notes, counts, streaming, robustness.

Saved answers live in ``tests/data/cleaner/answers``; ``expected/<name>.txt`` holds the result for the
answer cut into parts at script changes. Set ``TAMAKAMO_UPDATE_GOLDEN=1`` to rewrite those files after a
deliberate rule change, then review the diff.
"""

import json
import os
import random
import re
import time
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import pytest
import yaml

from tamakamo.output.cleaner import KINDS, Note, Speak, SpeechTextCleaner, clean_text, is_emoji

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "cleaner"
MANIFEST: dict[str, dict] = {
    name: entry
    for name, entry in json.loads((DATA / "answers.json").read_text(encoding="utf-8")).items()
    if not name.startswith("_")
}
UPDATE_GOLDEN = os.environ.get("TAMAKAMO_UPDATE_GOLDEN") == "1"

Part = tuple[str, str | None, int | None]  # text, language, sentence id
Item = Speak | Note


@pytest.fixture(autouse=True)
def _strict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Internal errors raise in tests instead of falling back to the uncleaned text."""
    monkeypatch.setattr(SpeechTextCleaner, "_strict", True)


# --- helpers --------------------------------------------------------------------------------------


def answer(name: str) -> str:
    return (DATA / "answers" / name).read_text(encoding="utf-8")


def run(parts: Iterable[Part]) -> tuple[list[Item], dict[str, int]]:
    """Clean parts in order and finish; all items and the counts."""
    cleaner = SpeechTextCleaner()
    items: list[Item] = []
    for text, language, sentence_id in parts:
        items += cleaner.clean(text, language, sentence_id)
    items += cleaner.finish()
    return items, dict(cleaner.counts)


def per_call(parts: Iterable[Part]) -> list[list[Item]]:
    """The items each call returns, ``finish`` last."""
    cleaner = SpeechTextCleaner()
    out = [cleaner.clean(text, language, sentence_id) for text, language, sentence_id in parts]
    return [*out, cleaner.finish()]


def by_lines(text: str, language: str | None = "en") -> list[Part]:
    """Every line one part and one sentence, its line break kept (section 6.15 "Lines")."""
    return [(line, language, n) for n, line in enumerate(text.splitlines(keepends=True))]


def spoken(items: Iterable[Item]) -> str:
    return " ".join(item.text for item in items if isinstance(item, Speak))


def nonzero(counts: dict[str, int]) -> dict[str, int]:
    return {kind: value for kind, value in counts.items() if value}


def say(text: str, language: str | None = "en") -> tuple[str, dict[str, int]]:
    items, counts = run(by_lines(text, language))
    return spoken(items), nonzero(counts)


def normalised(text: str) -> str:
    return " ".join(text.split())


def script(ch: str) -> str | None:
    """Unicode script of a letter (first word of its name: LATIN, CYRILLIC, ...), None otherwise."""
    if not ch.isalpha():
        return None
    return unicodedata.name(ch, "? ?").split()[0].capitalize()


def char_languages(text: str, scripts: dict[str, str | None], default: str | None) -> list[str | None]:
    """Language of every character as ``TagParser`` gives it (section 5.4 rule 1): a letter by its
    script, other characters with the preceding letter, at the start with the first letter."""
    unset = object()
    out: list[object] = []
    current: object = unset
    for ch in text:
        letter_script = script(ch)
        if letter_script is not None:
            current = scripts.get(letter_script, default)
        out.append(current)
    first = next((language for language in out if language is not unset), default)
    return [first if language is unset else language for language in out]  # type: ignore[misc]


def reference_parts(text: str, languages: list[str | None]) -> list[Part]:
    """Whole lines, each cut where the language changes; every line its own sentence."""
    parts: list[Part] = []
    pos = 0
    for n, line in enumerate(text.splitlines(keepends=True)):
        start = 0
        for p in range(1, len(line) + 1):
            if p == len(line) or languages[pos + p] != languages[pos + p - 1]:
                parts.append((line[start:p], languages[pos + start], n))
                start = p
        pos += len(line)
    return parts


def random_parts(text: str, languages: list[str | None], rng: random.Random, rate: float) -> list[Part]:
    """Cut every line where the language changes, and with probability ``rate`` at each other white
    space boundary or script change. At a white-space cut the segmenter may drop the spaces and start a
    new sentence (half of the cuts), as it does between sentences."""
    parts: list[Part] = []
    pos = 0
    sid = 0
    for line in text.splitlines(keepends=True):
        langs = languages[pos : pos + len(line)]
        pos += len(line)
        cuts: dict[int, bool] = {}  # position -> the segmenter drops the spaces there
        last_script = None
        for p, ch in enumerate(line):
            letter_script = script(ch)
            script_change = letter_script is not None and last_script not in (None, letter_script)
            if letter_script is not None:
                last_script = letter_script
            if p == 0:
                continue
            white = line[p - 1].isspace() != line[p].isspace()
            if langs[p] != langs[p - 1]:
                cuts[p] = False
            elif (white or script_change) and rng.random() < rate:
                cuts[p] = white and rng.random() < 0.5
        sid += 1
        bounds = sorted(cuts)
        for start, end in zip([0, *bounds], [*bounds, len(line)], strict=True):
            piece = line[start:end]
            if cuts.get(start):
                piece = piece.lstrip(" \t")
                sid += 1
            if cuts.get(end):
                piece = piece.rstrip(" \t")
            if piece:
                parts.append((piece, langs[start], sid))
    return parts


def sequence(items: list[Item]) -> list[tuple]:
    """Notes and the non-space characters with their language, whether a space precedes them and
    whether they start an item (where the space between two items is unknown)."""
    out: list[tuple] = []
    for item in items:
        if isinstance(item, Note):
            out.append(("note", item.language))
            continue
        space, first = False, True
        for ch in item.text:
            if ch == " ":
                space = True
                continue
            out.append(("char", ch, item.language, space, first))
            space, first = False, False
    return out


def assert_same_speech(expected: list[Item], got: list[Item]) -> None:
    """Same notes, same characters in the same languages, same spaces except between two items."""
    a, b = sequence(expected), sequence(got)
    for n, (x, y) in enumerate(zip(a, b, strict=False)):
        if x[0] == "note" or y[0] == "note":
            assert x == y, f"at {n}: {x} != {y}"
            continue
        assert x[1:3] == y[1:3], f"at {n}: {x[1:3]} != {y[1:3]}\n{spoken(expected)}\n{spoken(got)}"
        if not (x[4] or y[4]):
            assert x[3] == y[3], f"space before {n} ({x[1]!r}) differs\n{spoken(expected)}\n{spoken(got)}"
    assert len(a) == len(b), f"{spoken(expected)!r}\n!=\n{spoken(got)!r}"


def render(items: list[Item], counts: dict[str, int]) -> str:
    lines = [f"NOTE\t{item.language}" if isinstance(item, Note) else f"{item.language}\t{item.text}" for item in items]
    lines.append("counts\t" + json.dumps(nonzero(counts), ensure_ascii=False))
    return "\n".join(lines) + "\n"


# --- rules ----------------------------------------------------------------------------------------

RULES = [
    # headings
    ("# Title\n", "Title", {"heading": 1}),
    ("###### Six\n", "Six", {"heading": 1}),
    ("####### Seven\n", "# Seven", {"punctuation": 1}),
    ("#hashtag and #1\n", "#hashtag and #1", {}),
    ("## **Bold** heading\n", "Bold heading", {"heading": 1, "emphasis": 2}),
    # quotes
    ("> Quoted text\n", "Quoted text", {"quote": 1}),
    (">> Nested > quote\n", "Nested > quote", {"quote": 1}),
    ("> - item in a quote\n", "item in a quote", {"quote": 1, "list": 1}),
    ("> ## Heading in a quote\n", "Heading in a quote", {"quote": 1, "heading": 1}),
    # rules: horizontal rules, heading underlines, separator rows of tables without outer bars
    ("---\n", "", {"rule": 1, "empty": 1}),
    ("***\n", "", {"rule": 1, "empty": 1}),
    ("___\n", "", {"rule": 1, "empty": 1}),
    ("- - -\n", "", {"rule": 1, "empty": 1}),
    ("* * *\n", "", {"rule": 1, "empty": 1}),
    ("Title\n=====\n", "Title", {"rule": 1, "empty": 1}),
    (":---: | ---\n", "", {"rule": 1, "empty": 1}),
    ("--\n", "-", {"punctuation": 1}),
    # lists
    ("- item\n", "item", {"list": 1}),
    ("* item\n", "item", {"list": 1}),
    ("+ item\n", "item", {"list": 1}),
    ("• item\n", "item", {"list": 1}),
    ("    - nested item\n", "nested item", {"list": 1}),
    ("\t* tabbed item\n", "tabbed item", {"list": 1}),
    ("1. First step\n", "1. First step", {"list": 1}),
    ("12) Twelfth step\n", "12) Twelfth step", {"list": 1}),
    ("1.5 litres\n", "1.5 litres", {}),
    ("- [ ] open task\n", "open task", {"list": 1}),
    ("- [x] done task\n", "done task", {"list": 1}),
    ("-5 degrees\n", "-5 degrees", {}),
    ("— Привет, — сказал он.\n", "— Привет, — сказал он.", {}),
    # html
    ("<b>Bold</b> text<br>next line\n", "Bold text next line", {"html": 3}),
    ('<a href="https://x.y/?a=1&b=2" title="a > b">link</a>\n', "link", {"html": 2}),
    ("<BR>loud<HR/>\n", "loud", {"html": 2}),
    ("List<T>, Map<K, V> and Box<A> stay\n", "List<T>, Map<K, V> and Box<A> stay", {}),
    ("If a < b and b > c\n", "If a < b and b > c", {}),
    # links
    ("[the docs](https://example.com/a(b)c) here\n", "the docs here", {"link": 1}),
    ('![a cat](cat.png "title")\n', "a cat", {"link": 1}),
    ("[**bold** link](u) and [`code`](v)\n", "bold link and code", {"link": 2, "emphasis": 2, "inline_code": 1}),
    ("[not a link] and [x]\n", "[not a link] and [x]", {}),
    # bare URLs and e-mail addresses
    ("Visit https://example.com/path?q=1#top.\n", "Visit.", {"url": 1}),
    ("See www.example.org, then go\n", "See, then go", {"url": 1}),
    ("Mail ivan.petrov+news@example.co.uk!\n", "Mail!", {"url": 1}),
    ("(see https://en.wikipedia.org/wiki/Foo_(bar)) ok\n", "(see) ok", {"url": 1}),
    ("<https://example.com> or <me@example.com>\n", "or", {"url": 2}),
    ("Write to mailto:me@example.com now\n", "Write to now", {"url": 1}),
    ("**https://example.com**\n", "", {"url": 1, "emphasis": 2, "empty": 1}),
    ("@user and a@ b and example.com stay\n", "@user and a@ b and example.com stay", {}),
    # inline code
    ("Run `pip install x` now\n", "Run pip install x now", {"inline_code": 1}),
    ("`__init__` and `**kwargs` and `a|b`\n", "__init__ and **kwargs and a b", {"inline_code": 3, "pipe": 1}),
    ("`<br>` and `[x](y)` stay\n", "<br> and [x](y) stay", {"inline_code": 2}),
    # emphasis
    ("**bold** and __strong__\n", "bold and strong", {"emphasis": 4}),
    ("*italic* and _italic_\n", "italic and italic", {"emphasis": 4}),
    ("~~old~~ new\n", "old new", {"emphasis": 2}),
    ("***both***\n", "both", {"emphasis": 2}),
    ("**Note:** text\n", "Note: text", {"emphasis": 2}),
    ("(**bold**)\n", "(bold)", {"emphasis": 2}),
    ("snake_case_name and 2*3*4\n", "snake_case_name and 2*3*4", {}),
    ("a * b and a ** b\n", "a * b and a * b", {"punctuation": 1}),
    ("about ~5 km\n", "about ~5 km", {}),
    # pipes
    ("a | b | c\n", "a b c", {"pipe": 2}),
    ("a || b\n", "a b", {"pipe": 1}),
    # emoji
    ("Done ✅.\n", "Done.", {"emoji": 1}),
    ("Hi 👋🏽 there\n", "Hi there", {"emoji": 1}),
    ("Family 👨\u200d👩\u200d👧\u200d👦 and flags 🇮🇹🇷🇺 and 🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f\n", "Family and flags and", {"emoji": 3}),
    ("Key 1\ufe0f\u20e3 two\n", "Key 1 two", {"emoji": 1}),
    ("word🔥word\n", "word word", {"emoji": 1}),
    ("© 2024 Acme™\n", "2024 Acme", {"emoji": 2}),
    ("→ arrows ← stay, ★ goes ✓\n", "→ arrows ← stay, goes ✓", {"emoji": 1}),
    ("🔥 Hot\n", "Hot", {"emoji": 1}),
    # punctuation
    ("Wow!!! Really?? Hmm....\n", "Wow! Really? Hmm…", {"punctuation": 3}),
    ("Wait.. ok\n", "Wait. ok", {"punctuation": 1}),
    ("Pages 1..5 and 10...20\n", "Pages 1..5 and 10...20", {}),
    ("Range 3--4 vs a--b\n", "Range 3--4 vs a-b", {"punctuation": 1}),
    ("?!?! and … stay\n", "?!?! and … stay", {}),
    # white space and control characters
    ("tabs\tand   spaces  \n", "tabs and spaces", {}),
    ("Привет,\u00a0мир\n", "Привет, мир", {}),
    ("ctrl\x00chars\x07\n", "ctrlchars", {}),
    ("one\r\ntwo\rthree\n", "one two three", {}),
]


@pytest.mark.parametrize(("source", "expected", "counts"), RULES, ids=[repr(r[0])[:40] for r in RULES])
def test_rule(source: str, expected: str, counts: dict[str, int]) -> None:
    assert say(source) == (expected, counts)


def test_a_line_rule_applies_only_at_the_start_of_a_line() -> None:
    assert say("Text # not a heading - nor a bullet > nor a quote\n") == (
        "Text # not a heading - nor a bullet > nor a quote",
        {},
    )
    assert say("Text\n# Heading\n")[0] == "Text Heading"


def test_fenced_code_block_needs_the_same_fence_at_least_as_long() -> None:
    text = "Before\n````md\n```\nstill code\n````\nafter\n~~~\n```\ncode\n~~~ closed\nend\n"
    items, counts = run(by_lines(text))
    assert [i.text if isinstance(i, Speak) else "NOTE" for i in items] == ["Before", "NOTE", "after", "NOTE", "end"]
    assert counts["code_block"] == 2


def test_a_blank_line_ends_a_table_and_a_table_starts_with_its_note() -> None:
    items, counts = run(by_lines("Intro\n| a | b |\n|---|---|\n\n| c | d |\nAfter\n"))
    assert items == [Speak("Intro", "en"), Note("en"), Speak("After", "en")]
    assert counts["table"] == 2


# --- languages per part ---------------------------------------------------------------------------


def test_each_part_keeps_its_language_and_words_split_at_a_script_change_are_not_merged() -> None:
    parts: list[Part] = [("Скачайте ", "ru", 0), ("USB-", "en", 0), ("кабель.", "ru", 0)]
    assert per_call(parts) == [[Speak("Скачайте", "ru")], [Speak("USB-", "en")], [Speak("кабель.", "ru")], []]


def test_held_link_text_is_returned_later_with_its_own_language() -> None:
    parts: list[Part] = [("См. [документацию ", "ru", 0), ("API](https://example.com/api).", "en", 0)]
    assert per_call(parts) == [
        [Speak("См.", "ru")],
        [Speak("документацию", "ru"), Speak("API.", "en")],
        [],
    ]


def test_addresses_split_between_language_parts_are_removed_whole() -> None:
    parts: list[Part] = [
        ("Сайт ", "ru", 0),
        ("www.", "en", 0),
        ("госуслуги.рф, почта ", "ru", 0),
        ("ivan@", "en", 0),
        ("почта.рф, страница ", "ru", 0),
        ("https://", "en", 0),
        ("пример.рф/", "ru", 0),
        ("docs.", "en", 0),
    ]
    out = per_call(parts)
    assert out == [
        [Speak("Сайт", "ru")],
        [],
        [Speak(", почта", "ru")],
        [],
        [Speak(", страница", "ru")],
        [],
        [],
        [Speak(".", "en")],
        [],
    ]
    _, counts = run(parts)
    assert counts["url"] == 3
    assert counts["empty"] == 4  # "www.", "ivan@", "https://", "пример.рф/"


def test_sentence_ids_stand_for_the_spaces_the_segmenter_drops() -> None:
    # A long sentence cut inside a URL: the next sentence must not be taken for the URL's rest.
    parts: list[Part] = [("See https://example.com/a", "en", 0), ("next words.", "en", 1)]
    assert spoken(run(parts)[0]) == "See next words."
    # A sentence end right after a URL needs no sentence id.
    parts = [("Visit www.example.com.", "en", None), ("Then go on.", "en", None)]
    assert per_call(parts) == [[Speak("Visit.", "en")], [Speak("Then go on.", "en")], []]


def test_normal_text_at_the_end_of_a_part_is_never_held_back() -> None:
    for text in ("How are you?", "Hello there.", "Wait...", "Done!", "Version 3.12.", "e-mail", "50%"):
        cleaner = SpeechTextCleaner()
        expected = text.replace("...", "…")
        assert cleaner.clean(text, "en", 0) == [Speak(expected, "en")], text
    cleaner = SpeechTextCleaner()
    assert cleaner.clean("and so on", "en", 0) == [Speak("and so on", "en")]


def test_text_without_a_voice_passes_with_language_none() -> None:
    items, counts = run([("Привет ", None, 0), ("**world**\n", "en", 0)])
    assert items == [Speak("Привет", None), Speak("world", "en")]
    assert counts["emphasis"] == 2


def test_finish_decides_what_is_still_held() -> None:
    cleaner = SpeechTextCleaner()
    assert cleaner.clean("Read [the docs", "en", 0) == [Speak("Read", "en")]
    assert cleaner.finish() == [Speak("[the docs", "en")]


def test_clean_text_cleans_a_standalone_text() -> None:
    assert clean_text("**Готово** ✅!", "ru") == "Готово!"
    assert clean_text("```\ncode\n```") == ""


# --- notes ----------------------------------------------------------------------------------------


def notes(items: list[Item]) -> list[str | None]:
    return [item.language for item in items if isinstance(item, Note)]


def test_note_takes_the_language_with_most_letters_spoken() -> None:
    parts: list[Part] = [("Вот пример на ", "ru", 0), ("Python:\n", "en", 0), ("```python\n", "en", 1)]
    parts += [("print(1)\n", "en", 2), ("```\n", "en", 3)]
    items, _ = run(parts)
    assert items == [Speak("Вот пример на", "ru"), Speak("Python:", "en"), Note("ru")]


def test_note_takes_the_language_of_the_opening_line_when_nothing_was_spoken() -> None:
    parts: list[Part] = [("```python\n", "en", 0), ("x = 1\n", "en", 1), ("```\n", "en", 2), ("Готово.\n", "ru", 3)]
    assert run(parts)[0] == [Note("en"), Speak("Готово.", "ru")]
    assert run([("| a |\n", None, 0), ("Текст\n", "ru", 1)])[0] == [Note(None), Speak("Текст", "ru")]


def test_one_note_for_blocks_and_tables_with_nothing_spoken_between() -> None:
    text = "Intro\n```\na\n```\n\n🔥🔥\n---\n```\nb\n```\n| t |\n```\nc\n```\n## Next\n```\nd\n```\nEnd\n"
    items, counts = run(by_lines(text))
    assert [i.text if isinstance(i, Speak) else "NOTE" for i in items] == ["Intro", "NOTE", "Next", "NOTE", "End"]
    assert counts["code_block"] == 4 and counts["table"] == 1


def test_unspoken_text_does_not_count_as_spoken_between_blocks() -> None:
    parts: list[Part] = [("Код:\n", "ru", 0), ("```\n", "ru", 1), ("x\n", None, 2), ("```\n", None, 3)]
    parts += [("Текст без голоса\n", None, 4), ("```\n", "ru", 5), ("y\n", "ru", 6), ("```\n", "ru", 7)]
    items, _ = run(parts)
    assert notes(items) == ["ru"]
    assert spoken(items) == "Код: Текст без голоса"


def test_a_closing_fence_in_a_part_without_voice_closes_the_block() -> None:
    parts: list[Part] = [("Код:\n", "ru", 0), ("```\n", "ru", 1), ("x = 1\n", None, 2), ("```\n", None, 3)]
    parts.append(("Готово.\n", "ru", 4))
    assert run(parts)[0] == [Speak("Код:", "ru"), Note("ru"), Speak("Готово.", "ru")]


def test_an_unterminated_block_runs_to_the_end() -> None:
    items, counts = run(by_lines("Text\n```\ncode\nmore code"))
    assert items == [Speak("Text", "en"), Note("en")]
    assert counts["code_block"] == 1


# --- counts ---------------------------------------------------------------------------------------


def test_counts_cover_every_kind_and_are_read_only() -> None:
    cleaner = SpeechTextCleaner()
    counts = cleaner.counts
    assert tuple(counts) == KINDS and set(counts.values()) == {0}
    with pytest.raises(TypeError):
        counts["url"] = 1  # type: ignore[index]


def test_counts_per_kind_on_a_composed_answer() -> None:
    text = (
        "# Heading\n> quote\n---\n- item\n1. step\n<b>x</b>\n[a](b)\nhttps://x.y z\n`c`\n**e**\n"
        "a | b\n🔥\nWow!!\n```\ncode\n```\n| t |\n\n"
    )
    _, counts = run(by_lines(text))
    assert counts == {
        "code_block": 1,
        "table": 1,
        "rule": 1,
        "heading": 1,
        "quote": 1,
        "list": 2,
        "html": 2,
        "link": 1,
        "url": 1,
        "inline_code": 1,
        "emphasis": 2,
        "pipe": 1,
        "emoji": 1,
        "punctuation": 1,
        "empty": 6,  # "---", "🔥", both fence lines, the code line, the table line; not the blank line
    }


def test_empty_counts_parts_with_something_but_nothing_left() -> None:
    assert run([("\n", "en", 0), ("   ", "en", 1)])[1]["empty"] == 0
    assert run([("👍", "en", 0), ("https://x.y", "en", 1), ("ok", "en", 2)])[1]["empty"] == 2
    # A part whose text is held and spoken later is not empty.
    assert run([("Read [the ", "en", 0), ("docs](u)", "en", 0)])[1]["empty"] == 0


# --- saved answers --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_saved_answer_matches_its_expected_result(name: str) -> None:
    entry = MANIFEST[name]
    text = answer(name)
    items, counts = run(reference_parts(text, char_languages(text, entry["scripts"], entry["language"])))
    path = DATA / "expected" / (Path(name).stem + ".txt")
    got = render(items, counts)
    if UPDATE_GOLDEN:
        path.write_text(got, encoding="utf-8", newline="\n")
    assert got == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_saved_answer_keeps_letters_words_and_numbers_of_normal_text(name: str) -> None:
    entry = MANIFEST[name]
    text = answer(name)
    items, _ = run(by_lines(text, entry["language"]))
    texts = [item.text for item in items if isinstance(item, Speak)]
    # Nothing is invented or reordered: the spoken letters and digits are a subsequence of the source's.
    source = iter(ch for ch in text if ch.isalnum())
    assert all(ch in source for ch in "".join(texts) if ch.isalnum())
    # Every line of normal text (no markup, outside code blocks and tables) is spoken unchanged.
    for line in normal_lines(text):
        assert normalised(line) in texts, line


_MARKUP = re.compile(r"[*_`\[\]<>|#~]|https?:|www\.|@|([^\w\s])\1|^\s*(?:[-+•>]|\d+[.)])\s")


def normal_lines(text: str) -> list[str]:
    out: list[str] = []
    fence = ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence):
                fence = ""
            continue
        if stripped[:3] in ("```", "~~~"):
            fence = stripped[:3]
            continue
        if stripped.startswith("|") or not stripped or _MARKUP.search(line) or any(map(is_emoji, line)):
            continue
        out.append(line)
    return out


@pytest.mark.parametrize("name", [n for n in sorted(MANIFEST) if n.endswith(".txt")])
def test_plain_answers_and_script_lines_pass_unchanged(name: str) -> None:
    text = answer(name)
    items, counts = run(by_lines(text, MANIFEST[name]["language"]))
    assert [item.text for item in items] == [normalised(line) for line in text.splitlines()]
    assert set(nonzero(counts)) <= {"list"}


def test_standard_response_texts_pass_unchanged() -> None:
    checked = 0
    for path in sorted((ROOT / "responses").glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for entry in doc["responses"].values():
            variants = entry.get("text", [])
            for text in [variants] if isinstance(variants, str) else variants:
                assert clean_text(text, doc["language"]) == text
                checked += 1
    assert checked >= 30


# --- streaming ------------------------------------------------------------------------------------

MODES = ("one_language", "by_script", "unvoiced_script")


def languages_for(name: str, text: str, mode: str) -> list[str | None]:
    entry = MANIFEST[name]
    primary = entry["language"]
    if mode == "one_language":
        return [primary] * len(text)
    scripts = dict(entry["scripts"])
    if mode == "unvoiced_script":  # no voice for the script that is not the answer's own
        scripts = {s: (lang if lang == primary else None) for s, lang in scripts.items()}
    return char_languages(text, scripts, primary)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_streamed_parts_give_the_same_result_as_whole_lines(name: str, mode: str) -> None:
    text = answer(name)
    languages = languages_for(name, text, mode)
    expected, expected_counts = run(reference_parts(text, languages))
    del expected_counts["empty"]  # depends on the parts by definition
    rng = random.Random(f"{name}/{mode}")
    for _ in range(60):
        parts = random_parts(text, languages, rng, rate=rng.choice((0.2, 0.5, 1.0)))
        got, counts = run(parts)
        assert_same_speech(expected, got)
        del counts["empty"]
        assert counts == expected_counts


def test_random_parts_really_cut_the_answers() -> None:
    text = answer("ru_cable.md")
    languages = languages_for("ru_cable.md", text, "by_script")
    reference = reference_parts(text, languages)
    parts = random_parts(text, languages, random.Random(1), rate=1.0)
    assert len(parts) > 2 * len(reference) and len({p[2] for p in parts}) > len(text.splitlines())


# --- robustness -----------------------------------------------------------------------------------

_PIECES = [*"abcXYZ абвЖ 0123456789 \t\n\r.,!?;:-_*~`|#>+•[](){}<>\"'/\\@%&=^$…—«»é\u0301"] + [
    "https://", "www.", "mailto:", "```", "~~~", "**", "<b>", "</p>", "<a href='x'>", "](", "![", "- [x] ",
    "👍", "🏽", "\u200d", "🇮", "\ufe0f", "\u20e3", "\x00", "\x85", "\u2028", "\ud800", "\U000e0067",
]  # fmt: skip


def test_never_raises_on_random_garbage() -> None:
    rng = random.Random(2026)
    for n in range(3000):
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 60)))
        cleaner = SpeechTextCleaner()
        items: list[Item] = []
        pos = 0
        while pos < len(text):
            size = rng.randint(1, 12)  # any cut, also inside words and marks
            items += cleaner.clean(text[pos : pos + size], rng.choice(("en", "ru", None)), rng.choice((None, n, pos)))
            pos += size
        items += cleaner.finish()
        for item in items:
            assert isinstance(item, Speak | Note)
            if isinstance(item, Speak):
                assert item.text and item.text == item.text.strip() and "  " not in item.text
        assert all(isinstance(v, int) and v >= 0 for v in cleaner.counts.values())


def test_an_internal_error_falls_back_to_the_uncleaned_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SpeechTextCleaner, "_strict", False)

    def broken(self: SpeechTextCleaner, *args: object) -> list[Item]:
        raise RuntimeError("boom")

    cleaner = SpeechTextCleaner()
    monkeypatch.setattr(SpeechTextCleaner, "_clean", broken)
    assert cleaner.clean("  **a**\n b ", "en", 0) == [Speak("**a** b", "en")]
    assert cleaner.clean(None, "en") == []  # type: ignore[arg-type]
    monkeypatch.undo()
    monkeypatch.setattr(SpeechTextCleaner, "_strict", False)
    assert cleaner.clean("ok", "en") == [Speak("ok", "en")]


@pytest.mark.parametrize(
    "text",
    ["-" * 40000 + "\n", "x" + "*" * 40000, "1" + "." * 40000, " " * 40000 + "x", "`" * 40000, "a <" + "b" * 40000],
    ids=lambda t: repr(t[:4]),
)
def test_pathological_input_in_small_pieces_stays_linear(text: str) -> None:
    cleaner = SpeechTextCleaner()
    start = time.perf_counter()
    for pos in range(0, len(text), 7):
        cleaner.clean(text[pos : pos + 7], "en", 0)
    cleaner.finish()
    assert time.perf_counter() - start < 3.0


def test_emoji_table() -> None:
    from tamakamo.output import cleaner as module

    ranges = module._EMOJI_RANGES
    assert all(a <= b < c for (a, b), (c, _) in zip(ranges, ranges[1:], strict=False))
    for ch in "😀👍🏽🇮🇹❤✅⭐🥲🫠©®™‼⌚☀♻⚽✈🀄\ufe0f\u20e3\U000e0067":
        assert is_emoji(ch), hex(ord(ch))
    for ch in "aЖ1 →←✓°€№—…\u200d¨":
        assert not is_emoji(ch), hex(ord(ch))
