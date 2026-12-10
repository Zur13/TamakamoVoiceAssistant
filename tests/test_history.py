# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""History: the JSON Lines exchange store (architecture 4.5, 6.9, D19, HIS-1 ... HIS-9).

Covers V6 of architecture 13.2: the file after a restart, the limit, a broken line, every row of the
"LLM context" / "Repeat" table, delete and clear, the boundary, ``save_to_disk`` off and concurrent
access from several threads.
"""

import inspect
import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tamakamo.contracts.common import Answer, ErrorInfo, RequestData, Segment
from tamakamo.contracts.events import HistoryChanged
from tamakamo.contracts.history import HistoryAdmin, HistoryHead, HistoryStore
from tamakamo.history import HistoryFile

BASE = datetime(2026, 12, 7, 9, 0, 0, tzinfo=UTC)
SECRET = "Secret question about the Colosseum"
SECRET_ANSWER = "Secret answer about gladiators"

EXAMPLE_LINE = (
    '{"v":1,"id":"e7a41d","request_id":"r-0413","t":"2026-12-07T09:42:30Z","t_answer":"2026-12-07T09:42:34Z",'
    '"source":"voice","command_id":"question","title":"Question","phrase":"question",'
    '"data":{"text":"tell me about the colosseum","language":"en"},'
    '"answer":{"segments":[{"language":"en","text":"The Colosseum is a huge amphitheatre in Ro"}]},'
    '"status":"interrupted","stopped_at":"llm","complete":false,"context":true}'
)
EXAMPLE_BOUNDARY = '{"v":1,"kind":"new_dialog","t":"2026-12-07T10:00:00Z"}'


def at(seconds: int | str) -> str:
    if isinstance(seconds, str):
        return seconds
    return (BASE + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


class WallClock:
    """Injectable wall clock: every call one second later, from 10:00:00 on.

    Where boundaries must fall between exchanges, tests take command times from the same clock.
    """

    def __init__(self, start: int = 3599) -> None:
        self.seconds = start
        self._lock = threading.Lock()

    def __call__(self) -> str:
        with self._lock:
            self.seconds += 1
            return at(self.seconds)


def say(text: str, language: str | None = "en") -> Answer:
    return Answer(segments=(Segment(language, text),))


def head(
    t: int | str,
    *,
    command_id: str = "question",
    title: str = "Question",
    data: str | None = "tell me",
    context: bool = True,
    repeats: str | None = None,
    background: bool = False,
) -> HistoryHead:
    return HistoryHead(
        t=at(t),
        source="voice",
        command_id=command_id,
        title=title,
        phrase=title.lower(),
        data=None if data is None else RequestData(data, "en"),
        context=context,
        repeats=repeats,
        background=background,
    )


def entry_id(store: HistoryFile, request_id: str) -> str:
    return next(e.id for e in store.page(None, 100_000) if e.request_id == request_id)


def record(
    store: HistoryFile,
    request_id: str,
    t: int | str,
    *,
    answer: str | Answer | None = "An answer.",
    status: str = "done",
    complete: bool = True,
    stopped_at: str | None = None,
    error: str | None = None,
    repeatable: bool | None = None,
    **head_fields: Any,
) -> str:
    """One whole exchange: begin, update, finish. Returns the entry id."""
    store.begin(request_id, head(t, **head_fields))
    fields: dict[str, Any] = {}
    if answer is not None:
        fields["answer"] = answer if isinstance(answer, Answer) else say(answer)
    if complete:
        fields["complete"] = True
    if repeatable is not None:
        fields["repeatable"] = repeatable
    if fields:
        store.update(request_id, **fields)
    store.finish(request_id, status, stopped_at, ErrorInfo(error) if error else None)  # type: ignore[arg-type]
    return entry_id(store, request_id)


def file_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def exchange_ids(path: Path) -> list[str]:
    return [line["id"] for line in file_lines(path) if "id" in line]


def changes(bus: Any) -> list[tuple[str, str | None]]:
    events = bus.of("history.changed")
    assert all(isinstance(e, HistoryChanged) for e in events)
    return [(e.change, e.entry_id) for e in events]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "history" / "history.jsonl"


# --- contract and line format ---------------------------------------------------------------------


def test_implements_both_ports(path: Path) -> None:
    store = HistoryFile(path)
    for port in (HistoryStore, HistoryAdmin):
        for name, member in vars(port).items():
            if name.startswith("_") or not callable(member):
                continue
            mine = inspect.signature(getattr(store, name)).parameters
            theirs = [p for p in inspect.signature(member).parameters if p != "self"]
            assert [p for p in mine if p in theirs] == theirs, name


def test_line_format_is_the_architecture_example(path: Path) -> None:
    now = {"value": "2026-12-07T09:42:34Z"}
    store = HistoryFile(path, now=lambda: now["value"])
    store.begin(
        "r-0413",
        HistoryHead(
            t="2026-12-07T09:42:30Z",
            source="voice",
            command_id="question",
            title="Question",
            phrase="question",
            data=RequestData("tell me about the colosseum", "en", evidence="vad"),
            context=True,
        ),
    )
    store.update("r-0413", answer=say("The Colosseum is a huge amphitheatre in Ro"), stopped_at="llm")
    assert not path.exists()  # open entries live in memory only
    store.finish("r-0413", "interrupted")
    eid = entry_id(store, "r-0413")
    now["value"] = "2026-12-07T10:00:00Z"
    store.new_dialog()
    expected = EXAMPLE_LINE.replace('"e7a41d"', json.dumps(eid)) + "\n" + EXAMPLE_BOUNDARY + "\n"
    assert path.read_bytes() == expected.encode("utf-8")


def test_text_is_utf8_without_bom_and_optional_fields_round_trip(path: Path) -> None:
    store = HistoryFile(path, now=WallClock())
    answer = Answer(segments=(Segment("ru", "Привет,"), Segment(None, "世界")))
    eid = record(store, "r-1", 1, answer=answer, data="скажи привет", repeats=None)
    record(store, "r-2", 2, answer=Answer(standard="no_previous"), status="error", error="no_previous")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert "Привет".encode() in raw and b"\\u" not in raw
    second = file_lines(path)[1]
    assert second["answer"] == {"standard": "no_previous"} and second["error"] == {"code": "no_previous"}
    assert "stopped_at" not in second and "repeatable" not in second and "background" not in second
    assert HistoryFile(path).entry(eid) == store.entry(eid)


# --- recording rules ------------------------------------------------------------------------------


def test_exchange_is_appended_when_it_closes_and_events_follow_every_change(
    path: Path, recording_bus: Any
) -> None:
    store = HistoryFile(path, recording_bus.bus, now=WallClock())
    store.begin("r-1", head(1))
    eid = entry_id(store, "r-1")
    open_entry = store.entry(eid)
    assert open_entry is not None and open_entry.status is None and open_entry.t_answer is None
    store.update("r-1", answer=say("Part"))
    store.update("r-1", answer=say("Part"))  # no change, no event
    store.update("r-1", answer=say("Part one."), complete=True)
    assert not path.exists()
    store.finish("r-1", "done")
    assert exchange_ids(path) == [eid]
    closed = store.entry(eid)
    assert closed is not None and closed.status == "done" and closed.t_answer == "2026-12-07T10:00:00Z"
    store.update("r-1", complete=False)  # closed: ignored
    store.finish("r-1", "error")  # closed: ignored
    store.new_dialog()
    store.delete(eid, "answer")
    store.delete(eid, "request")
    store.clear()
    assert changes(recording_bus) == [
        ("added", eid),
        ("updated", eid),
        ("updated", eid),
        ("updated", eid),
        ("boundary", None),
        ("updated", eid),
        ("deleted", eid),
        ("cleared", None),
    ]


def test_finish_rules_for_stage_error_and_completeness(path: Path) -> None:
    store = HistoryFile(path)
    store.begin("r-1", head(1))
    store.update("r-1", answer=say("Some text"), complete=True, stopped_at="synthesis")
    store.update("r-1", stopped_at="playback")
    store.finish("r-1", "interrupted")  # keeps the stage from update
    store.begin("r-2", head(2))
    store.update("r-2", answer=say("Partial"), complete=True, stopped_at="llm")
    store.finish("r-2", "error", error=ErrorInfo("llm_timeout"))  # complete is always false with an error
    store.begin("r-3", head(3))
    store.finish("r-3", "interrupted")  # no stage known: working
    store.begin("r-4", head(4))
    store.update("r-4", stopped_at="llm")
    store.finish("r-4", "done")  # only interrupted keeps a stage
    one, two, three, four = store.page(None)
    assert (one.status, one.stopped_at, one.complete) == ("interrupted", "playback", True)
    assert (two.status, two.stopped_at, two.complete) == ("error", None, False)
    assert two.error == ErrorInfo("llm_timeout")
    assert (three.stopped_at, four.stopped_at) == ("working", None)


def test_background_task_opens_at_start_and_closes_at_its_end(path: Path) -> None:
    store = HistoryFile(path)
    store.begin("task-1", head(1, command_id="backup", title="Backup", context=False, background=True))
    store.update("task-1", answer=say("Copying files"), repeatable=True)  # never repeatable
    record(store, "r-2", 2)
    task = store.page(None)[0]
    assert task.request_id == "task-1" and task.status is None and task.background and not task.repeatable
    assert exchange_ids(path) == [entry_id(store, "r-2")]  # only closed exchanges are written
    store.finish("task-1", "interrupted")  # its Stop button
    task = store.page(None)[0]
    assert (task.status, task.stopped_at, task.repeatable) == ("interrupted", "script", False)
    line = file_lines(path)[-1]
    assert line["background"] is True and line["repeatable"] is False
    # Ordered by command time, after a restart too.
    assert [e.request_id for e in HistoryFile(path).page(None)] == ["task-1", "r-2"]


def test_close_at_exit_interrupts_open_entries(path: Path) -> None:
    store = HistoryFile(path)
    store.begin("r-1", head(1))
    store.update("r-1", answer=say("Half"), stopped_at="playback")
    store.begin("task-2", head(2, command_id="backup", title="Backup", context=False, background=True))
    store.begin("r-3", head(3))
    store.close()
    store.begin("r-4", head(4))  # after close: ignored
    lines = {line["request_id"]: line for line in file_lines(path)}
    assert set(lines) == {"r-1", "task-2", "r-3"}
    assert [(lines[r]["status"], lines[r]["stopped_at"]) for r in ("r-1", "task-2", "r-3")] == [
        ("interrupted", "playback"),
        ("interrupted", "script"),
        ("interrupted", "working"),
    ]


def test_bad_calls_raise(path: Path) -> None:
    store = HistoryFile(path)
    store.begin("r-1", head(1))
    with pytest.raises(TypeError):
        store.update("r-1", segments=())
    with pytest.raises(ValueError):
        store.finish("r-1", "finished")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.delete("x", "everything")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.set_storage(True, True, 0)
    with pytest.raises(ValueError):
        HistoryFile(path, max_entries=0)
    store.update("unknown", complete=True)  # unknown requests are ignored
    store.finish("unknown", "done")


# --- restart --------------------------------------------------------------------------------------


def test_history_survives_a_restart(path: Path) -> None:
    clock = WallClock()
    store = HistoryFile(path, now=clock)
    x = record(store, "r-1", clock(), command_id="echo", title="Echo", context=False, answer="Echo text.")
    record(store, "r-2", clock(), answer="First answer.")
    store.new_dialog()
    record(store, "r-3", clock(), answer="Second answer.")
    record(store, "r-4", clock(), command_id="repeat", title="Repeat", context=False, answer="Echo text.",
           repeats=x)  # fmt: skip
    record(store, "r-5", clock(), answer=Answer(standard="llm_unavailable"), status="error",
           error="llm_unavailable")  # fmt: skip
    record(store, "r-6", clock(), answer="Cut", status="interrupted", stopped_at="llm", complete=False)
    assert len(store.boundaries()) == 1 and store.boundaries()[0][1] == entry_id(store, "r-3")

    again = HistoryFile(path)
    assert again.page(None) == store.page(None)
    assert again.boundaries() == store.boundaries()
    assert again.recent(5) == store.recent(5)
    assert again.last_answer() == store.last_answer()
    assert again.explain_source(None) == store.explain_source(None)  # HIS-3: "explain more" after a restart
    assert again.write_error is None


# --- limit and rotation ---------------------------------------------------------------------------


def test_limit_removes_the_oldest_exchanges_from_memory_and_file(path: Path, recording_bus: Any) -> None:
    store = HistoryFile(path, recording_bus.bus, max_entries=3)
    ids = [record(store, f"r-{n}", n, answer=f"Answer {n}.") for n in range(1, 4)]
    store.begin("r-4", head(4))
    assert store.count == 3  # an open entry does not count until it closes
    store.update("r-4", answer=say("Answer 4."), complete=True)
    store.finish("r-4", "done")
    ids.append(entry_id(store, "r-4"))
    ids.append(record(store, "r-5", 5, answer="Answer 5."))
    assert [e.id for e in store.page(None)] == ids[2:]
    assert exchange_ids(path) == ids[2:]
    deleted = [eid for change, eid in changes(recording_bus) if change == "deleted"]
    assert deleted == ids[:2]

    store.set_storage(True, True, 2)  # a lowered limit applies at once
    assert exchange_ids(path) == ids[3:] and store.count == 2
    store.set_storage(True, True, 10)  # a raised one brings nothing back
    assert store.count == 2


def test_start_up_keeps_the_last_exchanges_and_rewrites_the_file(path: Path) -> None:
    store = HistoryFile(path)
    ids = [record(store, f"r-{n}", n) for n in range(1, 6)]
    again = HistoryFile(path, max_entries=2)
    assert [e.id for e in again.page(None)] == ids[3:]
    assert exchange_ids(path) == ids[3:]


def test_limit_counts_exchanges_not_boundaries(path: Path) -> None:
    clock = WallClock()
    store = HistoryFile(path, max_entries=2, now=clock)
    record(store, "r-1", clock())
    store.new_dialog()
    e2 = record(store, "r-2", clock())
    store.new_dialog()
    e3 = record(store, "r-3", clock())
    kinds = [line.get("kind", line.get("id")) for line in file_lines(path)]
    assert kinds == [e2, "new_dialog", e3]  # the boundary left in front of everything is dropped
    assert store.boundaries() == [("2026-12-07T10:00:05Z", e3)]


def test_open_entry_keeps_older_exchanges_until_it_closes(path: Path) -> None:
    store = HistoryFile(path, max_entries=1)
    e1 = record(store, "r-1", 1)
    store.begin("r-2", head(2))
    source = store.explain_source("r-2")
    assert source is not None and source.id == e1
    store.update("r-2", answer=say("New."), complete=True)
    store.finish("r-2", "done")
    assert [e.request_id for e in store.page(None)] == ["r-2"]


# --- broken lines ---------------------------------------------------------------------------------


def test_broken_lines_are_skipped_logged_without_text_and_dropped_at_the_next_rewrite(
    path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = HistoryFile(path)
    good = record(store, "r-1", 1, answer="Kept answer.")
    future = json.dumps({"v": 2, "kind": "something", "text": "from a newer version"})
    unknown_kind = json.dumps({"v": 1, "kind": "pinned", "t": at(1)})
    with path.open("ab") as fh:
        fh.write(f"not json at all {SECRET}\n".encode())
        fh.write((json.dumps({"v": 1, "id": "zz", "title": SECRET}) + "\n").encode())  # fields missing
        fh.write(b"\xff\xfe broken bytes\n")
        fh.write((future + "\r\n").encode())
        fh.write((unknown_kind + "\n").encode())
        fh.write(b"\n")
        fh.write(EXAMPLE_LINE[:60].encode())  # a line cut by a crash, no line break

    with caplog.at_level(logging.DEBUG, logger="tamakamo.history"):
        again = HistoryFile(path)
    assert [e.id for e in again.page(None)] == [good]
    skipped = [r.getMessage() for r in caplog.records if "skipped" in r.getMessage()]
    assert len(skipped) == 4  # three broken lines and the cut one; other versions and kinds are kept
    assert SECRET not in caplog.text and "Colosseum" not in caplog.text

    added = record(again, "r-2", 2, answer="New answer.")  # appended after the cut line, not onto it
    assert [e.id for e in HistoryFile(path).page(None)] == [good, added]

    again.delete(good, "request")  # a rewrite drops the broken lines and keeps the other versions
    text = path.read_text(encoding="utf-8")
    assert SECRET not in text and "broken" not in text and "Kept answer" not in text
    assert text.splitlines()[:2] == [future, unknown_kind] and len(text.splitlines()) == 3
    assert exchange_ids(path) == [added]


# --- the "LLM context" / "Repeat" table -----------------------------------------------------------

REPEATED = "repeated"  # placeholder for the id of the exchange a "repeat" repeated

TABLE: list[tuple[str, dict[str, Any], bool, bool, str]] = [
    # (case, subject exchange, in LLM context, "repeat" source, what "explain more" takes)
    ("llm done", {}, True, True, "subject"),
    ("llm interrupted at playback, complete", {"status": "interrupted", "stopped_at": "playback"}, True, True, "subject"),
    ("llm stopped at synthesis, complete", {"status": "interrupted", "stopped_at": "synthesis"}, True, True, "subject"),
    ("llm replaced at synthesis before its first sound",
     {"status": "interrupted", "stopped_at": "synthesis", "repeatable": False}, True, False, "subject"),
    ("llm interrupted at playback, incomplete",
     {"status": "interrupted", "stopped_at": "playback", "complete": False}, False, False, "subject"),
    ("llm interrupted at llm with text",
     {"status": "interrupted", "stopped_at": "llm", "complete": False, "answer": "The Colos"}, False, False, "subject"),
    ("llm interrupted at llm without text",
     {"status": "interrupted", "stopped_at": "llm", "complete": False, "answer": None}, False, False, "base"),
    ("llm error with text", {"status": "error", "error": "llm_timeout"}, False, False, "subject"),
    ("llm error with a standard response only",
     {"status": "error", "error": "llm_unavailable", "answer": Answer(standard="llm_unavailable")}, False, False, "base"),
    ("echo done", {"command_id": "echo", "title": "Echo", "context": False}, False, True, "subject"),
    ("script done", {"command_id": "date", "title": "Date", "context": False}, False, True, "subject"),
    ("echo interrupted at playback, complete",
     {"command_id": "echo", "title": "Echo", "context": False, "status": "interrupted", "stopped_at": "playback"},
     False, True, "subject"),
    ("echo replaced before its first sound",
     {"command_id": "echo", "title": "Echo", "context": False, "status": "interrupted", "stopped_at": "synthesis",
      "repeatable": False}, False, False, "subject"),
    ("standalone repeat", {"command_id": "repeat", "title": "Repeat", "context": False, "repeats": REPEATED},
     False, True, "repeated"),
    ("foreground script interrupted at script",
     {"command_id": "date", "title": "Date", "context": False, "status": "interrupted", "stopped_at": "script",
      "complete": False}, False, False, "subject"),
    ("foreground script interrupted at script with all its text",
     {"command_id": "date", "title": "Date", "context": False, "status": "interrupted", "stopped_at": "script"},
     False, False, "subject"),
    ("muted script", {"command_id": "date", "title": "Date", "context": False, "repeatable": False},
     False, False, "subject"),
    ("background task", {"command_id": "backup", "title": "Backup", "context": False, "background": True},
     False, False, "base"),
    ("repeat during a sounding answer",
     {"command_id": "repeat", "title": "Repeat", "context": False, "repeats": REPEATED, "answer": None,
      "complete": False}, False, False, "repeated"),
    ("stop", {"command_id": "stop", "title": "Stop", "context": False, "answer": Answer(standard="stopped"),
              "complete": False}, False, False, "base"),
    ("llm answer deleted", {"delete_answer": True}, False, False, "base"),
    ("echo answer deleted", {"command_id": "echo", "title": "Echo", "context": False, "delete_answer": True},
     False, False, "base"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("subject", "in_context", "repeat_source", "explained"),
    [pytest.param(*row[1:], id=row[0]) for row in TABLE],
)
def test_context_and_repeat_table(
    path: Path, subject: dict[str, Any], in_context: bool, repeat_source: bool, explained: str
) -> None:
    store = HistoryFile(path)
    repeated = record(store, "r-repeated", 1, command_id="echo", title="Echo", context=False, answer="Echoed.")
    base = record(store, "r-base", 2, answer="Base answer.")
    fields = dict(subject)
    delete_answer = fields.pop("delete_answer", False)
    if fields.get("repeats") == REPEATED:
        fields["repeats"] = repeated
    fields.setdefault("answer", "Subject answer.")
    target = record(store, "r-subject", 3, **fields)
    if delete_answer:
        store.delete(target, "answer")
    expected_explain = {"subject": target, "base": base, "repeated": repeated}[explained]

    for view in (store, HistoryFile(path)):  # the same after a restart
        context = [e.id for e in view.recent(5)]
        assert context == ([base, target] if in_context else [base])
        last = view.last_answer()
        assert last is not None and last.id == (target if repeat_source else base)
        source = view.explain_source(None)
        assert source is not None and source.id == expected_explain


def test_explain_source_takes_the_text_it_has_and_skips_the_replaced_request(path: Path) -> None:
    store = HistoryFile(path)
    e1 = record(store, "r-1", 1, answer="First.")
    e2 = record(store, "r-2", 2, answer="Second.")
    store.begin("r-3", head(3, command_id="date", title="Date", context=False))  # a muted script, still running
    store.update("r-3", answer=say("Partial output"))
    e3 = entry_id(store, "r-3")
    source = store.explain_source(None)
    assert source is not None and source.id == e3 and source.answer == say("Partial output")
    assert store.explain_source("r-3").id == e2  # type: ignore[union-attr]
    assert store.last_answer().id == e2  # type: ignore[union-attr]  # open: never a "repeat" source
    assert store.last_answer(exclude="r-2").id == e1  # type: ignore[union-attr]


def test_explain_source_with_a_repeat_whose_exchange_is_gone(path: Path) -> None:
    store = HistoryFile(path)
    x = record(store, "r-1", 1, command_id="echo", title="Echo", context=False, answer="Echoed.")
    r = record(store, "r-2", 2, command_id="repeat", title="Repeat", context=False, answer="Echoed.", repeats=x)
    store.delete(x, "answer")  # the repeated exchange has no text: the repeat is skipped
    assert store.explain_source(None) is None
    store.delete(x, "request")  # no longer stored: the repeat stands for itself
    assert store.explain_source(None).id == r  # type: ignore[union-attr]


def test_recent_counts_back_from_before_oldest_first(path: Path) -> None:
    store = HistoryFile(path)
    ids = [record(store, f"r-{n}", n, answer=f"Answer {n}.") for n in range(1, 6)]
    echo = record(store, "r-6", 6, command_id="echo", title="Echo", context=False)
    store.begin("r-7", head(7))  # open: never in recent
    assert [e.id for e in store.recent(2)] == ids[3:]
    assert [e.id for e in store.recent(2, before=ids[3])] == ids[1:3]
    assert [e.id for e in store.recent(10, before=ids[0])] == []
    assert store.recent(3, before="unknown") == [] and store.recent(0) == []
    assert [e.id for e in store.recent(2, for_context=False)] == [ids[4], echo]


# --- the dialogue boundary ------------------------------------------------------------------------


def test_boundary_limits_context_and_explain_more_but_not_repeat(path: Path, recording_bus: Any) -> None:
    clock = WallClock()
    store = HistoryFile(path, recording_bus.bus, now=clock)
    store.new_dialog()  # nothing to separate yet
    assert store.boundaries() == [] and not path.exists()
    e1 = record(store, "r-1", clock())
    store.new_dialog()
    store.new_dialog()  # already the latest item
    assert [c for c, _ in changes(recording_bus)].count("boundary") == 1
    assert store.recent(3) == []
    assert store.explain_source(None) is None  # HIS-8: "explain more" gives no_previous
    assert store.last_answer().id == e1  # type: ignore[union-attr]
    assert store.recent(3, for_context=False)[0].id == e1
    e2 = record(store, "r-2", clock())
    assert [e.id for e in store.recent(3)] == [e2]
    assert store.explain_source(None).id == e2  # type: ignore[union-attr]
    assert store.boundaries() == [("2026-12-07T10:00:02Z", e2)]
    assert sum(1 for line in file_lines(path) if line.get("kind") == "new_dialog") == 1


def test_open_request_before_the_boundary_stays_in_the_old_dialogue(path: Path) -> None:
    clock = WallClock()
    store = HistoryFile(path, now=clock)
    store.begin("r-1", head(clock()))
    store.new_dialog()
    store.update("r-1", answer=say("Done."), complete=True)
    store.finish("r-1", "done")
    assert store.recent(3) == [] and store.explain_source(None) is None
    assert HistoryFile(path).explain_source(None) is None


def test_repeat_after_the_boundary_explains_the_exchange_it_repeated(path: Path) -> None:
    clock = WallClock()
    store = HistoryFile(path, now=clock)
    x = record(store, "r-1", clock(), answer="Old answer.")
    store.new_dialog()
    record(store, "r-2", clock(), command_id="repeat", title="Repeat", context=False, answer="Old answer.",
           repeats=x)  # fmt: skip
    assert store.explain_source(None).id == x  # type: ignore[union-attr]
    assert store.recent(3) == []  # still not context


# --- delete and clear -----------------------------------------------------------------------------


def test_delete_request_removes_the_exchange_from_disk(path: Path) -> None:
    store = HistoryFile(path)
    secret = record(store, "r-1", 1, data=SECRET, answer=SECRET_ANSWER)
    kept = record(store, "r-2", 2)
    store.delete(secret, "request")
    assert SECRET.encode() not in path.read_bytes() and SECRET_ANSWER.encode() not in path.read_bytes()
    assert [e.id for e in HistoryFile(path).page(None)] == [kept]
    assert not list(path.parent.glob("*.tmp"))


def test_delete_answer_keeps_the_request(path: Path) -> None:
    store = HistoryFile(path)
    eid = record(store, "r-1", 1, data=SECRET, answer=SECRET_ANSWER)
    store.delete(eid, "answer")
    assert SECRET_ANSWER.encode() not in path.read_bytes() and SECRET.encode() in path.read_bytes()
    line = file_lines(path)[0]
    assert line["answer"] is None and line["answer_deleted"] is True
    assert line["context"] is False and line["repeatable"] is False
    entry = HistoryFile(path).entry(eid)
    assert entry is not None and entry.answer is None and entry.answer_deleted and entry.data is not None


def test_open_entries_cannot_be_deleted(path: Path) -> None:
    store = HistoryFile(path)
    store.begin("r-1", head(1))
    eid = entry_id(store, "r-1")
    store.delete(eid, "request")
    store.delete(eid, "answer")
    store.delete("unknown", "request")
    entry = store.entry(eid)
    assert entry is not None and entry.status is None and not entry.answer_deleted


def test_clear_drops_open_entries_too_and_they_are_never_written(path: Path, recording_bus: Any) -> None:
    store = HistoryFile(path, recording_bus.bus)
    record(store, "r-1", 1, data=SECRET)
    store.begin("r-2", head(2))
    store.begin("task-3", head(3, command_id="backup", title="Backup", context=False, background=True))
    store.clear()
    assert store.page(None) == [] and path.read_bytes() == b""
    before = len(changes(recording_bus))
    store.update("r-2", answer=say(SECRET_ANSWER), complete=True)
    store.finish("r-2", "done")
    store.finish("task-3", "done")
    store.close()
    assert path.read_bytes() == b"" and store.page(None) == []
    assert len(changes(recording_bus)) == before and changes(recording_bus)[-1] == ("cleared", None)
    assert HistoryFile(path).page(None) == []


# --- storage switches -----------------------------------------------------------------------------


def test_save_to_disk_off_keeps_history_in_memory(path: Path) -> None:
    store = HistoryFile(path, save_to_disk=False, now=WallClock())
    eid = record(store, "r-1", 1)
    store.new_dialog()
    store.delete(eid, "answer")
    store.close()
    assert not path.exists()
    assert store.entry(eid) is not None


def test_switching_save_off_leaves_the_file_and_changes_only_remove_its_lines(path: Path) -> None:
    store = HistoryFile(path)
    old1 = record(store, "r-1", 1, answer=SECRET_ANSWER)
    old2 = record(store, "r-2", 2, answer="Old two.")
    store.set_storage(True, False, 1000)
    before = path.read_bytes()
    mem = record(store, "r-3", 3, answer="Memory only text.")
    assert path.read_bytes() == before
    assert [e.id for e in store.page(None)] == [old1, old2, mem]

    store.delete(old1, "request")
    assert exchange_ids(path) == [old2] and SECRET_ANSWER.encode() not in path.read_bytes()
    store.delete(old2, "answer")
    assert file_lines(path)[0]["answer_deleted"] is True
    store.delete(mem, "answer")  # an in-memory exchange: the file is not touched
    assert b"Memory only" not in path.read_bytes() and exchange_ids(path) == [old2]
    store.clear()  # deletes the old file
    assert not path.exists()
    record(store, "r-4", 4)
    store.close()
    assert not path.exists()


def test_switching_save_back_on_writes_only_later_exchanges(path: Path) -> None:
    store = HistoryFile(path)
    first = record(store, "r-1", 1)
    store.set_storage(True, False, 1000)
    record(store, "r-2", 2, answer="Memory only text.")
    store.set_storage(True, True, 1000)
    third = record(store, "r-3", 3)
    assert exchange_ids(path) == [first, third]
    assert b"Memory only" not in path.read_bytes()


def test_old_file_is_loaded_while_saving_is_off(path: Path) -> None:
    first = record(HistoryFile(path), "r-1", 1)
    store = HistoryFile(path, save_to_disk=False, max_entries=2)
    assert [e.id for e in store.page(None)] == [first]
    record(store, "r-2", 2)
    record(store, "r-3", 3)  # the limit trims memory; the file is left as it is
    assert [e.request_id for e in store.page(None)] == ["r-2", "r-3"]
    assert exchange_ids(path) == [first]
    store.set_storage(True, True, 2)  # saving on again: the file is brought to the limit
    assert exchange_ids(path) == []


def test_disabled_history_records_nothing(path: Path, recording_bus: Any) -> None:
    store = HistoryFile(path, recording_bus.bus, enabled=False)
    store.begin("r-1", head(1))
    store.update("r-1", answer=say("Answer."), complete=True)
    store.finish("r-1", "done")
    store.new_dialog()
    store.close()
    assert store.page(None) == [] and not path.exists() and changes(recording_bus) == []


def test_switching_history_off_drops_open_entries_and_hides_history_from_requests(
    path: Path, recording_bus: Any
) -> None:
    store = HistoryFile(path, recording_bus.bus)
    e1 = record(store, "r-1", 1)
    store.begin("r-2", head(2))
    e2 = entry_id(store, "r-2")
    store.set_storage(False, True, 1000)
    assert ("deleted", e2) in changes(recording_bus)
    assert [e.id for e in store.page(None)] == [e1]  # stored exchanges stay visible and deletable
    assert store.recent(3) == [] and store.last_answer() is None and store.explain_source(None) is None
    store.finish("r-2", "done")
    assert exchange_ids(path) == [e1]
    store.set_storage(True, True, 1000)
    assert store.last_answer().id == e1  # type: ignore[union-attr]


# --- search and export ----------------------------------------------------------------------------


def test_search_and_export(path: Path) -> None:
    store = HistoryFile(path, now=WallClock())
    e1 = record(store, "r-1", 1, data="Tell me about Rome", answer="Rome is old.")
    e2 = record(store, "r-2", 2, answer="The Colos", status="interrupted", stopped_at="llm", complete=False)
    e3 = record(store, "r-3", 3, command_id="echo", title="Echo", data=None,
                answer=Answer(standard="llm_timeout"), status="error", error="llm_timeout")  # fmt: skip
    store.begin("task-4", head(4, command_id="backup", title="Backup", data=None, context=False, background=True))
    e4 = entry_id(store, "task-4")
    assert [e.id for e in store.search("rome")] == [e1]
    assert [e.id for e in store.search("COLOS")] == [e2]
    assert [e.id for e in store.search("echo")] == [e3]
    assert store.search("  ") == []

    assert store.export([e3, e1, "unknown", e2, e4]) == (
        "[2026-12-07T09:00:01Z] Question: Tell me about Rome\n"
        "[2026-12-07T10:00:00Z] Rome is old.\n"
        "\n"
        "[2026-12-07T09:00:02Z] Question: tell me\n"
        "[2026-12-07T10:00:01Z] The Colos [interrupted: llm]\n"
        "\n"
        "[2026-12-07T09:00:03Z] Echo\n"
        "[2026-12-07T10:00:02Z] [llm_timeout] [error: llm_timeout]\n"
        "\n"
        "[2026-12-07T09:00:04Z] Backup\n"
        "[running]\n"
    )


def test_page_returns_older_exchanges_oldest_first(path: Path) -> None:
    store = HistoryFile(path)
    ids = [record(store, f"r-{n}", n) for n in range(1, 8)]
    assert [e.id for e in store.page(None, 3)] == ids[4:]
    assert [e.id for e in store.page(ids[4], 3)] == ids[1:4]
    assert [e.id for e in store.page(ids[1], 3)] == ids[:1]
    assert store.page("unknown") == [] and store.page(None, 0) == []


# --- file failures --------------------------------------------------------------------------------


def test_unwritable_file_keeps_history_working_in_memory(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "history"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    path = blocker / "history.jsonl"
    with caplog.at_level(logging.DEBUG, logger="tamakamo.history"):
        store = HistoryFile(path)
        first = record(store, "r-1", 1, data=SECRET, answer=SECRET_ANSWER)
        assert store.write_error == "write: FileExistsError"
        assert store.last_answer().id == first  # type: ignore[union-attr]
        blocker.unlink()
        second = record(store, "r-2", 2)  # the next write rewrites everything that is pending
    assert store.write_error is None
    assert exchange_ids(path) == [first, second]
    assert SECRET not in caplog.text and SECRET_ANSWER not in caplog.text


def test_unreadable_file_is_merged_before_it_is_written(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = record(HistoryFile(path), "r-1", 1, answer="Old answer.")
    before = path.read_bytes()
    blocked = {"on": True}
    real_read = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if blocked["on"] and self == path:
            raise PermissionError(13, "locked")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    store = HistoryFile(path)
    assert store.write_error == "read: PermissionError" and store.page(None) == []
    new = record(store, "r-2", 2)
    assert real_read(path) == before  # never overwritten with less
    assert store.write_error == "read: PermissionError"
    blocked["on"] = False
    newer = record(store, "r-3", 3)
    assert exchange_ids(path) == [old, new, newer]
    assert [e.id for e in store.page(None)] == [old, new, newer]
    assert store.write_error is None


def test_directory_in_place_of_the_file(path: Path) -> None:
    path.mkdir(parents=True)
    store = HistoryFile(path)
    assert store.write_error is not None and store.write_error.startswith("read: ")
    eid = record(store, "r-1", 1)
    assert store.explain_source(None).id == eid  # type: ignore[union-attr]
    assert path.is_dir()


# --- threads --------------------------------------------------------------------------------------


def test_concurrent_access_from_several_threads(path: Path, recording_bus: Any) -> None:
    store = HistoryFile(path, recording_bus.bus, max_entries=40, now=WallClock())
    errors: list[BaseException] = []
    done = threading.Event()

    def writer(n: int) -> None:
        try:
            for i in range(30):
                rid = f"r-{n}-{i}"
                store.begin(rid, head(n * 100 + i))
                store.update(rid, answer=say(f"Answer {n} {i}"))
                store.update(rid, complete=True)
                store.finish(rid, "done")
                if i % 10 == 9:
                    store.new_dialog()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            while not done.is_set():
                store.recent(3)
                store.last_answer()
                store.explain_source(None)
                page = store.page(None, 10)
                store.search("answer")
                store.export([e.id for e in page])
                store.boundaries()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    writers = [threading.Thread(target=writer, args=(n,)) for n in range(6)]
    readers = [threading.Thread(target=reader) for _ in range(2)]
    for thread in readers + writers:
        thread.start()
    for thread in writers:
        thread.join()
    done.set()
    for thread in readers:
        thread.join()

    assert errors == []
    assert store.count == 40
    assert sorted(exchange_ids(path)) == sorted(e.id for e in store.page(None))
    assert HistoryFile(path, max_entries=40).page(None) == store.page(None)
    published = changes(recording_bus)
    assert sum(1 for c, _ in published if c == "added") == 180
    assert sum(1 for c, _ in published if c == "deleted") == 140
