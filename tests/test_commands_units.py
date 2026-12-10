# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""commands units: segmenter (RUN-8, RUN-14), command records (CMD-2, 4.4), scripts (CMD-11 ... CMD-15)."""

import random
from pathlib import Path

import pytest

from tamakamo.commands.records import CommandsFile, builtin_commands, parse_commands
from tamakamo.commands.scripts import ScriptsFile, checksum_state, command_line, file_sha256
from tamakamo.commands.segmenter import Segmenter
from tamakamo.core.files import dump_yaml, load_yaml, load_yaml_file

ROOT = Path(__file__).resolve().parents[1]

ANSWERS = [
    [("Привет! Это тест. ", "ru"), ("USB", "en"), ("-кабель стоит 5.99 евро. ", "ru")],
    [("## Steps\n1. First step.\n2. Second? Yes!!\n\n", "en"), ("Ciao «amico». Fine", "it")],
    [("He said \"stop.\" Then left… And? ", "en"), ("Il 5. maggio, alle 10.30. ", "it")],
    [("No ending at all and a very long run without any punctuation " * 12, "en")],
]


def run(pieces: list[tuple[str, str | None]]) -> list:
    seg = Segmenter()
    out = []
    for text, lang in pieces:
        out += seg.feed(text, lang)
    return out + seg.flush()


@pytest.mark.parametrize("answer", ANSWERS)
def test_streaming_equals_complete(answer: list[tuple[str, str]]) -> None:
    complete = run(answer)
    rng = random.Random(42)
    for _ in range(300):
        pieces = []
        for text, lang in answer:
            i = 0
            while i < len(text):
                k = rng.randint(1, 9)
                pieces.append((text[i : i + k], lang))
                i += k
        assert run(pieces) == complete


def test_sentences_lines_and_language_parts() -> None:
    parts = run(ANSWERS[0] + ANSWERS[1])
    texts = [(p.text, p.language, p.sentence_id) for p in parts]
    assert texts[:4] == [("Привет!", "ru", 0), ("Это тест.", "ru", 1), ("USB", "en", 2), ("-кабель стоит 5.99 евро.", "ru", 2)]
    assert ("## Steps\n", "en", 3) in texts and ("1. First step.\n", "en", 4) in texts
    assert all(p.text.strip() for p in parts)
    assert [p.last for p in parts if p.sentence_id == 2] == [False, True]


def test_ordinals_and_times_do_not_end_sentences() -> None:
    texts = [p.text for p in run(ANSWERS[2])]
    assert texts == ['He said "stop."', "Then left…", "And?", "Il 5. maggio, alle 10.30."]


def test_long_runs_are_cut_at_a_space() -> None:
    parts = run(ANSWERS[3])
    assert len(parts) > 1 and all(len(p.text) <= 400 for p in parts)


# --- records --------------------------------------------------------------------------------------


def builtin_records() -> list[dict]:
    data = load_yaml_file(ROOT / "builtin" / "en.yaml").data
    return builtin_commands(data, "en", {})


def test_builtins_follow_the_fixed_types() -> None:
    commands, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": builtin_records()})))
    assert errors == []
    assert {c.id: c.action_type for c in commands.commands} == {
        "echo": "core.echo", "question": "llm.answer", "repeat": "core.repeat", "explain": "llm.explain", "stop": "core.stop",
    }  # fmt: skip
    explain = commands.get("explain")
    assert explain.history_depth() == 1 and explain.data_mode == "optional"
    assert commands.get("repeat").resolved_data_language("it") is None
    assert commands.get("echo").resolved_data_language("it") == "it"
    assert commands.get("question").answer_language("ru", "en") == "ru"


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        ({"data": {"language": "none", "mode": "optional"}}, "needs mode none"),
        ({"data": {"max_seconds": 0}}, "positive number"),
        ({"action": {"type": "llm.explain", "params": {"history": 0}}}, "from 1 to 3"),
        ({"action": {"type": "llm.answer", "params": {"history": 4}}}, "from 0 to 3"),
        ({"action": {"type": "script.run", "params": {"script": "s", "run": "sometimes"}}}, "foreground or background"),
        ({"action": {"type": "script.run", "params": {"script": "s", "timeout_s": 5}}}, "needs run: background"),
        ({"phrases": {"english": ["x"]}}, "language code"),
    ],
)
def test_command_validation(record: dict, fragment: str) -> None:
    base = {"id": "c1", "title": "C", "action": {"type": "core.echo"}, "data": {"language": "en", "mode": "required"}}
    base.update(record)
    _, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": [base]})))
    assert errors and fragment in str(errors[0]) and errors[0].line is not None, errors


def test_unknown_command_fields_are_kept(tmp_path: Path) -> None:
    record = {"id": "c1", "action": {"type": "core.echo"}, "future_field": {"x": 1}}
    commands, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": [record]})))
    assert errors == [] and commands.get("c1").extra == {"future_field": {"x": 1}}


def test_invalid_commands_file_keeps_the_last_valid_version(tmp_path: Path) -> None:
    file = CommandsFile(tmp_path / "commands.yaml")
    assert file.load(builtin_records()) == []
    assert (tmp_path / "commands.yaml").exists() and len(file.current.commands) == 5
    (tmp_path / "commands.yaml").write_text("version: 1\ncommands:\n  - id: Bad Id\n", encoding="utf-8")
    errors = file.load()
    assert errors and errors[0].line == 3
    assert len(file.current.commands) == 5


def test_a_broken_file_at_start_uses_the_kept_copy(tmp_path: Path) -> None:
    path = tmp_path / "commands.yaml"
    CommandsFile(path).load(builtin_records())
    kept = load_yaml_file(tmp_path / "commands.last-valid.yaml").data
    kept["commands"] = kept["commands"][:2]
    CommandsFile(path).save(kept["commands"])  # a valid edit: two commands, kept again
    path.write_text("version: 1\ncommands: [oops\n", encoding="utf-8")
    file = CommandsFile(path)  # the next start
    assert file.load(builtin_records())
    assert [c.id for c in file.current.commands] == ["echo", "question"]
    assert path.read_text(encoding="utf-8") == "version: 1\ncommands: [oops\n"  # left for the user to fix


def test_a_broken_file_without_a_kept_copy_uses_the_builtins(tmp_path: Path) -> None:
    path = tmp_path / "commands.yaml"
    path.write_text("Set-Content settings.yaml\n", encoding="utf-8")  # a scalar, not commands
    file = CommandsFile(path)
    errors = file.load(builtin_records())
    assert errors and "mapping" in str(errors[0])
    assert len(file.current.commands) == 5 and file.current.get("echo").phrases
    assert not (tmp_path / "commands.last-valid.yaml").exists()  # only a valid file is kept


# --- scripts --------------------------------------------------------------------------------------


def test_interpreters_by_extension() -> None:
    from tamakamo.commands.scripts import ScriptRecord

    def rec(path: str) -> ScriptRecord:
        return ScriptRecord("s", "S", (path, "--flag"), None, 5, "stdin", "say", "en", None)

    assert command_line(rec(r"C:\t\a.ps1")) == ["powershell.exe", "-NoProfile", "-File", r"C:\t\a.ps1", "--flag"]
    assert command_line(rec(r"C:\t\a.cmd"))[:3] == ["cmd.exe", "/d", "/c"]
    assert command_line(rec(r"C:\t\a.py"), python="py.exe")[:3] == ["py.exe", "-X", "utf8"]
    assert command_line(rec(r"C:\t\a.exe")) == [r"C:\t\a.exe", "--flag"]
    with pytest.raises(ValueError):
        command_line(rec(r"C:\t\a.js"))


def test_changed_script_needs_confirmation_again(tmp_path: Path) -> None:
    script = tmp_path / "s.py"
    script.write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "scripts.yaml").write_text(
        f"version: 1\nscripts:\n  - id: s\n    argv: ['{script.as_posix()}']\n    confirmed: {{sha256: {file_sha256(script)}}}\n",
        encoding="utf-8",
    )
    scripts = ScriptsFile(tmp_path / "scripts.yaml")
    assert scripts.load() == []
    assert checksum_state(scripts.get("s")) is None
    script.write_text("print(2)\n", encoding="utf-8")
    assert checksum_state(scripts.get("s")) == "changed"
    script.unlink()
    assert checksum_state(scripts.get("s")) == "missing"
