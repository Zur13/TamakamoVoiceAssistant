# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``TagParser``: architecture 5.4 rules 1-9, LNG-7, LNG-13."""

import random
import re

import pytest

from tamakamo.contracts.common import Segment
from tamakamo.llm.tags import (
    NESTED_TAG,
    NO_VOICE,
    SCRIPT_MISMATCH,
    UNCLOSED_FRAGMENT,
    UNKNOWN_TAG,
    UNPAIRED_TAG,
    UNTAGGED_WORD,
    TagParser,
    join_deltas,
)

PROFILE = ("en", "ru", "it")

# Saved answers of gemma-3-27b-it-qat to the 24-request tag set (12 ordinary n01-n12, 12 hard h01-h12),
# paired-tag form, from the prototype's LLM experiment of 2026-12-07; answer language Russian, output
# languages Russian, English, Italian. They include the model's real mistakes: misplaced and unpaired
# closing tags, untagged text, foreign words inside <ru>, a URL outside tags.
SAVED_ANSWERS = [
    "<ru>По-английски это будет:</ru><en>I work.</en><ru>А по-итальянски так:</ru><it>Io lavoro.</it>",
    "<ru>По-итальянски «добрый вечер» будет </ru><it>Buonasera</it>. <ru>Например: </ru><it>Buonasera, come stai?</it><ru>, что означает \"Добрый вечер, как дела?\".</ru>",
    "<ru>Конечно, вот перевод:</ru><it>Dov'è la farmacia più vicina?</it>",
    "<ru>Конечно.</ru><en>“I missed the train because I overslept.”</en>",
    "<ru>Разница между </ru><it>sapere</it><ru>и </ru><it>conoscere</it><ru>в том, что </ru><it>sapere</it><ru>означает знать информацию или как что-то делать, а </ru><it>conoscere</it><ru>— знать людей или места.</ru> <en>For example:</en> <it>Io so nuotare</it><ru>(Я умею плавать)</ru> <it>e Io conosco Marco</it><ru>(Я знаю Марко).</ru>",
    "<ru>Итальянский глагол </ru><it>parlare</it> <ru>в настоящем времени спрягается следующим образом:</ru> \n\n<it>io parlo</it>, <it>tu parli</it>, <it>lui/lei parla</it>, <it>noi parliamo</it>, <it>voi parlate</it>, <it>loro parlano</it>.",
    "<ru>По-английски </ru><en>please</en><ru>— это </en><en>please</en><ru>, </en><en>thank you</en><ru>— это </en><en>thank you</en><ru>, а </en><en>sorry</en><ru>или </en><en>excuse me</en><ru>. По-итальянски же, </ru><it>per favore</it><ru>означает </en><en>please</en><ru>, </it><it>grazie</it><ru>— это </en><en>thank you</en><ru>, а </it><it>scusi</it><ru>или </it><it>mi scusi</it><ru>— это </en><en>sorry</en><ru>.</ru>",
    "<ru>Английские слова </ru><en>make</en><ru>и </ru><en>do</en><ru>имеют разные значения, хотя оба переводятся как «делать». Например, мы </ru><en>make</en><ru>чай — </ru><it>we make tea</it><ru>, а </ru><en>do</en><ru>домашнее задание — </ru><it>we do homework</it>.</ru>",
    "<ru>По-итальянски попросить счёт в ресторане можно так:</ru><it>Il conto, per favore?</it><ru>Или просто</ru><it>Conto!</it>",
    "<ru>«Божественную комедию» написал Данте Алигьери.</ru> <it>Dante Alighieri</it> <ru>Он работал над ней в XIV веке, примерно с 1308 по 1320 год.</ru>",
    "<en>Photosynthesis is the process by which plants use sunlight to synthesize foods from carbon dioxide and water.</en>",
    "<it>Mi chiamo Assistente, sono un'assistente virtuale e posso aiutarti con traduzioni, informazioni generali e rispondere alle tue domande.</it>",
    "<ru>IT-отдел отвечает за поддержание и развитие компьютерных систем, сетей и программного обеспечения компании.</ru><en>“IT department”</en><it>“Dipartimento IT”</it><ru> — так это называется на английском и итальянском языках соответственно.</ru>",
    "<ru>Слова </ru><en>is</en><ru>, </ru><en>or</en><ru> и </ru><en>no</en><ru> — это очень распространенные части английской речи.</ru> <en>Is</en><ru> используется как форма глагола “to be” для третьего лица единственного числа, например: </ru><en>He is a doctor.</en><ru> Слово </ru><en>or</en><ru> означает \"или\" и соединяет варианты выбора: </ru><en>Would you like tea or coffee?</en><ru> А </ru><en>no</en><ru> – это отрицание, например: </ru><en>No, thank you.</en>",
    "<ru>Сокращение ID обычно означает “identification”, то есть удостоверение личности.</ru><ru>IT — это сокращение от “information technology”, что переводится как информационные технологии.</ru><en>Show your ID, please.</en><it>Mostra il tuo documento, per favore.</it>",
    "<ru>Двухбуквенные коды ISO 639-1 для указанных языков следующие: русский – </ru><en>ru</en>, <ru>английский – </ru><en>en</en>, <ru>итальянский – </ru><it>it</it>, <ru>норвежский – </ru><en>no</en>, <ru>исландский – </ru><en>is</en>, <ru>датский – </ru><en>da</en>, <ru>белорусский – </ru><en>be</en>, <ru>иврит – </ru><en>he</en>, <ru>индонезийский – </ru><en>id</en>, <ru>ория – </ru><en>or</en>. </ru>",
    "<ru>По-английски дата 7 марта 2024 года читается как: </ru><en>March the seventh, twenty twenty-four.</en><ru>Номер рейса AZ 1234 произносится как: </ru><en>AZ one two three four.</en><ru>А по-итальянски дата 7 марта 2024 года будет: </ru><it>il sette marzo duemila ventiquattro.</it>",
    "<ru>По-итальянски </ru><it>notizie</it><ru> означает «новости», а </ru><it>chi siamo</it><ru> — «о нас». Адрес итальянской версии сайта: </ru>https://example.com/it/news?id=42&lang=it<ru>.</ru>",
    "<ru>Вот цвета радуги по-итальянски с русским переводом:</ru> <it>Rosso</it><ru> - красный, </ru><it>Arancione</it><ru> - оранжевый, </ru><it>Giallo</it><ru> - жёлтый, </ru><it>Verde</it><ru> - зелёный, </ru><it>Blu</it><ru> - синий, </ru><it>Indaco</it><ru> - тёмно-синий, </ru><it>Viola</it><ru> - фиолетовый.</ru>",
    "<ru>Вот известная цитата о времени:</ru><en>“Time flies.”</en><ru>Эта фраза означает, что время проходит очень быстро.</ru> <it>Il tempo vola!</it>",
    "<ru>Вот как это будет на других языках:</ru><en>My name is Anna.</en><it>Mi chiamo Anna.</it><ru>В английском языке имя идёт после фразы «my name is», а в итальянском — после глагола «chiamo».</ru>",
    "<ru>Конечно, вот подробный план изучения итальянского языка с нуля на три месяца.</ru>\n\n<en>Month 1: Foundations</en><it>Ciao!</it> <ru>Первый месяц посвящен основам: алфавит, произношение, базовые приветствия и прощания. Изучите глаголы </it><it>essere</it><ru> (быть) и </it><it>avere</it><ru> (иметь). Начните с простых фраз:</it> <it>Mi chiamo…</it><ru>(My name is…), </it><it>Come stai?</it><ru>(How are you?), </it><it>Sto bene, grazie.</it><ru>(I’m fine, thank you.)</ru> \n\n<en>Month 2: Building Vocabulary and Simple Sentences</en><ru>Второй месяц – расширение словарного запаса и формирование простых предложений. Освойте основные числа, цвета, дни недели и названия предметов вокруг вас. Практикуйте глаголы в настоящем времени:</it> <it>Io mangio…</it><ru>(I eat…), </it><it>Tu bevi?</it><ru>(Do you drink?), </it><it>Lui/Lei parla italiano.</it><ru>(He/She speaks Italian.)</ru>",
    "<ru>Вот как это будет:</ru> <it>NO, NO, NO!</it><en>YES!</en> <ru>Обратите внимание, что в английском языке восклицательный знак обязателен.</ru>",
    "<ru>Слово </ru><it>da</it><ru> в итальянском языке имеет много значений, но часто оно означает «из» или «от». Например: </ru><it>Vengo da Roma</it><ru>(Я приехал из Рима) и </ru><it>Un regalo da mio fratello</it><ru>(Подарок от моего брата). А английское слово </ru><en>it</en><ru> – это местоимение третьего лица единственного числа, означающее «он», «она» или «оно». Например: </ru><en>It is raining</en><ru>(Идет дождь) и </ru><en>I like it</en><ru>(Мне это нравится).</ru>",
]  # fmt: skip

_SHORT_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9_-]*>")


def parse(text: str, answer: str = "ru", allowed=PROFILE, command=None, global_=None) -> tuple[list[Segment], TagParser]:
    parser = TagParser(allowed, answer, command, global_)
    return join_deltas(parser.parse(text)), parser


def pairs(segments: list[Segment]) -> list[tuple[str | None, str]]:
    return [(s.language, s.text) for s in segments]


def stream(text: str, cuts: list[int], answer: str = "ru", allowed=PROFILE, command=None, global_=None):
    parser = TagParser(allowed, answer, command, global_)
    out = []
    start = 0
    for cut in [*cuts, len(text)]:
        out.extend(parser.feed(text[start:cut]))
        start = cut
    out.extend(parser.finish())
    return join_deltas(out), parser


# --- rules 1-4 on small cases ---------------------------------------------------------------------


def test_tags_split_by_language() -> None:
    segs, parser = parse(SAVED_ANSWERS[0])
    assert pairs(segs) == [
        ("ru", "По-английски это будет:"), ("en", "I work."), ("ru", "А по-итальянски так:"), ("it", "Io lavoro."),
    ]  # fmt: skip
    assert not parser.violations


def test_words_are_runs_of_one_script() -> None:
    segs, _ = parse("<ru>Купи USB-кабель</ru>", allowed=PROFILE)
    # "USB" is a Latin word inside a Russian fragment: the tag is not trusted for it (rule 5); the
    # hyphen joins the preceding word of the fragment.
    assert pairs(segs) == [("ru", "Купи "), ("en", "USB-"), ("ru", "кабель")]


def test_combining_marks_stay_in_the_word() -> None:
    segs, _ = parse("<ru>Заме́тка</ru>")
    assert pairs(segs) == [("ru", "Заме́тка")]


def test_text_without_letters_joins_neighbouring_words() -> None:
    # after a word: joins it, in the same fragment
    assert pairs(parse("<en>Hello, 42!</en>")[0]) == [("en", "Hello, 42!")]
    # at the start of the answer: held for the following word
    assert pairs(parse("«<it>Ciao</it>»")[0]) == [("it", "«Ciao»")]
    # at the start of a fragment (here the untagged gap between two fragments): the following word
    assert pairs(parse("<it>Buonasera</it>. <ru>Например</ru>")[0]) == [("it", "Buonasera"), ("ru", ". Например")]


def test_text_without_letters_at_the_end_or_in_an_empty_fragment() -> None:
    assert pairs(parse("<ru>Привет</ru>.")[0]) == [("ru", "Привет.")]
    assert pairs(parse("<ru>Ответ: </ru><en>42</en><ru> и всё</ru>")[0]) == [("ru", "Ответ: "), ("en", "42"), ("ru", " и всё")]
    assert pairs(parse("42.")[0]) == [("ru", "42.")]  # no word at all: the answer language


def test_no_nesting_an_opening_tag_starts_a_new_fragment() -> None:
    segs, parser = parse("<ru>Слово <it>ciao</it> значит привет</ru>")
    assert pairs(segs) == [("ru", "Слово "), ("it", "ciao"), ("ru", " значит привет")]
    assert parser.violations[NESTED_TAG] == 1
    assert parser.violations[UNPAIRED_TAG] == 1  # the final </ru>: its fragment ended at <it>
    assert parser.violations[UNTAGGED_WORD] == 2


def test_unpaired_extra_and_unknown_tags_are_dropped_text_kept() -> None:
    segs, parser = parse("<ru>Да</en> <b>нет</b> <de>Hallo</de>")
    assert pairs(segs) == [("ru", "Да нет "), ("en", "Hallo")]
    assert parser.violations[UNPAIRED_TAG] == 1
    assert parser.violations[UNKNOWN_TAG] == 4


def test_fragment_open_at_the_end_closes() -> None:
    segs, parser = parse("<ru>Привет <en>hello")
    assert pairs(segs) == [("ru", "Привет "), ("en", "hello")]
    assert parser.violations[UNCLOSED_FRAGMENT] == 1


def test_tag_codes_are_case_insensitive() -> None:
    assert pairs(parse("<RU>Привет</Ru><EN>hi</en>")[0]) == [("ru", "Привет"), ("en", "hi")]


@pytest.mark.parametrize(
    "text",
    ["a < b", "x<3 y", "<<en>z</en>", "1 <= 2", "<verylongtag>w</verylongtag>", "<en-US>q</en-US>", "end <"],
)
def test_text_that_is_no_tag_is_kept(text: str) -> None:
    segs, _ = parse(text, answer="en")
    assert "".join(s.text for s in segs) == _strip_valid_tags(text)


def test_tag_buffer_never_exceeds_the_longest_valid_tag() -> None:
    parser = TagParser(PROFILE, "en")
    assert parser.feed("<en") == []  # may still be a tag
    assert join_deltas(parser.feed(">hi")) == [Segment("en", "hi")]
    parser = TagParser(PROFILE, "en")
    out = parser.feed("Hi <abcd")  # longer than "</en>": decided at once
    assert "".join(d.text for d in out) == "Hi <abcd"


def test_a_word_split_across_deltas_keeps_its_first_decision() -> None:
    parser = TagParser(PROFILE, "ru")
    first = parser.feed("<it>Buona")
    rest = parser.feed("sera</it> <en>ok</en>")
    rest += parser.finish()
    assert pairs(join_deltas(first + rest)) == [("it", "Buonasera"), ("en", " ok")]


def test_tags_never_reach_the_output() -> None:
    for text in SAVED_ANSWERS:
        segs, _ = parse(text)
        joined = "".join(s.text for s in segs)
        assert not re.search(r"</?(ru|en|it)>", joined)


# --- LNG-13: voice by script ----------------------------------------------------------------------


def test_lng13_cyrillic_keeps_the_answer_voice_whatever_is_set() -> None:
    text = "Слово ciao <en>значит</en> привет"
    for command in (None, {"cyrillic": "it", "latin": "it"}):
        segs, _ = parse(text, command=command, global_={"cyrillic": "en"})
        assert all(s.language == "ru" for s in segs if re.search("[а-я]", s.text))


def test_lng13_latin_words_follow_steps_2_to_5() -> None:
    text = "<it>Prego</it><ru>, слово ciao значит привет</ru>"
    # (2) the command's default for the script
    assert _voice_of("ciao", parse(text, command={"latin": "en"}, global_={"latin": "en"})[0]) == "en"
    # (3) the latest tag of that script earlier in the answer
    assert _voice_of("ciao", parse(text, global_={"latin": "en"})[0]) == "it"
    # (4) the global default
    assert _voice_of("ciao", parse("Слово ciao", global_={"latin": "it"})[0]) == "it"
    # (5) the first output language of the script
    assert _voice_of("ciao", parse("Слово ciao")[0]) == "en"


def test_lng13_answer_language_comes_first_when_it_writes_the_script() -> None:
    segs, parser = parse("ciao Привет", answer="it", command={"latin": "en"})
    assert pairs(segs) == [("it", "ciao "), ("ru", "Привет")]
    assert parser.violations[UNTAGGED_WORD] == 2


def test_lng13_defaults_outside_the_profile_or_script_are_skipped() -> None:
    # "de" is not an output language; "ru" does not write Latin: both are skipped
    segs, _ = parse("Слово ciao", command={"latin": "de"}, global_={"latin": "ru"})
    assert _voice_of("ciao", segs) == "en"


def test_lng13_script_without_an_output_language_is_shown_not_spoken() -> None:
    segs, parser = parse("<ru>По-гречески</ru> <el>Καλημέρα</el>")
    assert pairs(segs) == [("ru", "По-гречески"), (None, " Καλημέρα")]
    assert parser.violations[NO_VOICE] == 1
    assert parser.violations[UNKNOWN_TAG] == 2  # el is not in the profile


def test_lng13_without_settings_every_latin_and_cyrillic_word_is_spoken() -> None:
    for text in SAVED_ANSWERS:
        segs, _ = parse(text)
        for seg in segs:
            if re.search("[A-Za-zА-Яа-яЁё]", seg.text):
                assert seg.language is not None


def test_script_mismatch_inside_a_tag() -> None:
    segs, parser = parse("<it>Слово привет ciao</it>")
    assert pairs(segs) == [("ru", "Слово привет "), ("it", "ciao")]
    assert parser.violations[SCRIPT_MISMATCH] == 2


def test_multi_script_languages() -> None:
    segs, parser = parse("<ja>東京はとてもカッコいい</ja><zh>你好</zh>", answer="en", allowed=("en", "ja", "zh"))
    assert pairs(segs) == [("ja", "東京はとてもカッコいい"), ("zh", "你好")]
    assert not parser.violations
    # a zh voice still matches Han letters without a tag
    assert pairs(parse("Hello 你好", answer="en", allowed=("en", "zh"))[0]) == [("en", "Hello "), ("zh", "你好")]


def test_violations_hold_only_codes() -> None:
    _, parser = parse(SAVED_ANSWERS[6])  # n07: many unpaired closing tags
    assert parser.violations[UNPAIRED_TAG] > 0
    assert all(re.fullmatch("[a-z_]+", key) for key in parser.violations)


def test_no_text_is_lost() -> None:
    for text in SAVED_ANSWERS:
        segs, _ = parse(text)
        assert "".join(s.text for s in segs) == _strip_valid_tags(text)


# --- rule 9: streaming equals complete parsing ----------------------------------------------------


@pytest.mark.parametrize("index", range(len(SAVED_ANSWERS)))
def test_streaming_equals_complete_parsing_on_saved_answers(index: int) -> None:
    text = SAVED_ANSWERS[index]
    settings = [dict(), dict(command={"latin": "it"}), dict(answer="en", global_={"cyrillic": "ru"})]
    rng = random.Random(index)
    for kwargs in settings:
        whole, whole_parser = parse(text, **kwargs)
        cut_sets = [list(range(1, len(text))), []]  # one character at a time; one piece
        for _ in range(20):
            cut_sets.append(sorted(rng.sample(range(1, len(text)), rng.randint(1, min(40, len(text) - 1)))))
        for cuts in cut_sets:
            streamed, streamed_parser = stream(text, cuts, **kwargs)
            assert streamed == whole, (index, cuts[:10])
            assert streamed_parser.violations == whole_parser.violations


def test_finish_is_idempotent_and_feed_after_finish_fails() -> None:
    parser = TagParser(PROFILE, "en")
    assert join_deltas(parser.feed("<en>hi <")) == [Segment("en", "hi ")]
    assert join_deltas(parser.finish()) == [Segment("en", "<")]  # a buffered "<" at the end is text
    assert parser.finish() == []
    with pytest.raises(RuntimeError):
        parser.feed("x")


# --- helpers --------------------------------------------------------------------------------------


def _strip_valid_tags(text: str) -> str:
    """The input without the tags the parser drops: short tag-shaped strings (not longer than
    ``</xx>``), which is every valid or unknown tag of the profile."""
    return re.sub(r"</?[A-Za-z][A-Za-z0-9_-]{0,1}>", "", text)


def _voice_of(word: str, segments: list[Segment]) -> str | None:
    for seg in segments:
        if word in seg.text:
            return seg.language
    raise AssertionError(word)
