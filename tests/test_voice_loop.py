# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Request -> result loop with test providers (ARC-6, sections 6.4, 6.6, 6.9, 6.10; CMD-13, CMD-18 ... CMD-23, CMD-26)."""

from pathlib import Path

import pytest

from voice_loop import Loop, make_loop

LONG = "First sentence of a long answer. Second sentence keeps going. Third sentence is here. Fourth one ends it."


@pytest.fixture
def loop(tmp_path: Path, recording_bus) -> Loop:  # type: ignore[no-untyped-def]
    lp = make_loop(tmp_path, recording_bus)
    yield lp
    lp.close()


def topics(lp: Loop, rid: str) -> list[str]:
    out = []
    for e in lp.events():
        if getattr(e, "request_id", None) == rid:
            label = e.topic
            if e.topic == "request.stage":
                label += f":{e.stage}"
            if e.topic == "result.say" and e.standard:
                label += f":{e.standard}"
            out.append(label)
    return out


# --- basic commands -------------------------------------------------------------------------------


def test_echo_speaks_and_records(loop: Loop) -> None:
    rid = loop.intake("echo", "sound check one two. Second sentence")
    loop.wait(lambda: loop.finished(rid))
    assert loop.player.texts() == ["sound check one two.", "Second sentence"]
    entry = loop.entry(rid)
    assert entry.status == "done" and entry.complete is True
    assert "".join(s.text for s in entry.answer.segments) == "sound check one two. Second sentence"
    seq = topics(loop, rid)
    assert seq.index("output.resume") < seq.index("result.say") < seq.index("result.done") < seq.index("request.finished")
    assert seq.count("request.finished") == 1
    assert loop.player.cues() >= 2  # listening and intake_closed cues (RUN-3)


def test_question_streams_sentences_from_the_llm(loop: Loop) -> None:
    loop.llm.answers.append("The Colosseum is in Rome. It held fifty thousand people.")
    rid = loop.intake("question", "tell me about the colosseum")
    loop.wait(lambda: loop.finished(rid))
    assert loop.player.texts() == ["The Colosseum is in Rome.", "It held fifty thousand people."]
    request = loop.llm.requests[0]
    assert request.user_text == "tell me about the colosseum" and request.action_type == "llm.answer"
    stages = [e.stage for e in loop.events("request.stage") if e.request_id == rid]
    assert stages[:2] == ["working", "llm"] and "synthesis" in stages and "playback" in stages


def test_required_data_missing_gives_no_data(loop: Loop) -> None:
    rid = loop.intake("question", None)
    loop.wait(lambda: any(e.request_id == rid for e in loop.events("speech.done")))
    assert [e.standard for e in loop.events("result.say") if e.request_id == rid] == ["no_data"]
    assert loop.player.texts() == ["I didn't hear anything after the command"]
    assert loop.entry(rid).status == "error"
    assert loop.llm.requests == []


def test_not_recognized_after_silence(loop: Loop) -> None:
    rid = loop.intake(None)
    loop.wait(lambda: loop.player.texts() == ["Command not recognized"])
    assert "request.finished" not in topics(loop, rid)


# --- replacement and resume (CMD-23, section 6.10) -------------------------------------------------


def test_new_command_replaces_a_sounding_answer(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    first = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    second = loop.intake("echo", "short echo")
    loop.wait(lambda: loop.finished(second))
    assert loop.player.texts()[-1] == "short echo"
    assert "Fourth one ends it." not in loop.player.texts()
    old = topics(loop, first)
    assert "request.replaced" in old and old.count("request.finished") == 1
    new = topics(loop, second)
    assert new.index("request.stage:working") < new.index("output.resume")
    assert loop.entry(first).status == "interrupted"
    assert loop.entry(first).stopped_at in ("synthesis", "playback")


def test_silence_after_the_wake_phrase_resumes_the_interrupted_sentence(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    loop.intake(None, speech_after_pause=False)
    loop.wait(lambda: loop.finished(rid))
    texts = loop.player.texts()
    assert texts.count("Second sentence keeps going.") == 1  # replayed whole after the cut
    assert "Command not recognized" not in texts
    assert texts[-1] == "Fourth one ends it."
    assert loop.entry(rid).status == "done"


def test_speech_after_the_pause_gets_not_recognized_first(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    loop.intake(None, speech_after_pause=True)
    loop.wait(lambda: loop.finished(rid))
    texts = loop.player.texts()
    assert texts.index("Command not recognized") < texts.index("Second sentence keeps going.")


def test_a_command_that_cannot_run_answers_and_the_answer_resumes(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    refused = loop.intake("question", None)  # no data
    loop.wait(lambda: loop.finished(rid))
    texts = loop.player.texts()
    assert texts.index("I didn't hear anything after the command") < texts.index("Second sentence keeps going.")
    assert "request.replaced" not in topics(loop, rid)
    assert loop.entry(refused).status == "error"


def test_aborted_intake_only_resumes(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    aborted = loop.intake(None, aborted="mic")
    loop.wait(lambda: loop.finished(rid))
    published = [t for t in topics(loop, aborted) if t not in ("input.state", "request.received")]
    assert published == ["output.resume"]
    assert loop.player.texts()[-1] == "Fourth one ends it."


# --- stop -----------------------------------------------------------------------------------------


def test_voice_stop_interrupts_everything(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    stop = loop.intake("stop", intake_cue=False)
    loop.wait(lambda: loop.finished(stop))
    loop.wait(lambda: any(e.request_id == stop for e in loop.events("speech.done")))
    cancels = loop.events("request.cancel")
    assert cancels and cancels[0].by == "voice" and cancels[0].request_id is None
    assert "Fourth one ends it." not in loop.player.texts()
    assert loop.entry(rid).status == "interrupted"
    assert loop.entry(stop).status == "done"
    seq = [e.topic for e in loop.events() if getattr(e, "request_id", "x") in (stop, None) and e.topic in ("request.cancel", "result.say", "output.resume")]
    assert seq == ["request.cancel", "result.say", "output.resume"]


def test_manual_stop_stops_without_the_microphone(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    loop.manual_stop("key")
    loop.wait(lambda: loop.entry(rid).status == "interrupted")
    loop.wait(lambda: any(e.standard == "stopped" for e in loop.events("result.say")))
    assert loop.llm.cancelled or loop.entry(rid).stopped_at in ("synthesis", "playback")


# --- repeat and explain more (CMD-20, CMD-21) -----------------------------------------------------


def test_repeat_during_a_sounding_answer_rewinds_it(loop: Loop) -> None:
    loop.llm.answers.append(LONG)
    rid = loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Third sentence"))
    repeat = loop.intake("repeat")
    loop.wait(lambda: loop.finished(rid))
    texts = loop.player.texts()
    assert texts.count("First sentence of a long answer.") == 2
    resumes = [e for e in loop.events("output.resume") if e.request_id == repeat]
    assert resumes and resumes[0].rewind == rid
    entry = loop.entry(repeat)
    assert entry.status == "done" and entry.repeats is not None and entry.answer is None
    assert loop.entry(rid).status == "done"


def test_repeat_without_a_sounding_answer_speaks_the_last_answer(loop: Loop) -> None:
    empty = loop.intake("repeat")
    loop.wait(lambda: any(e.standard == "no_previous" for e in loop.events("result.say")))
    assert loop.entry(empty).status == "error"
    echo = loop.intake("echo", "remember this")
    loop.wait(lambda: loop.finished(echo))
    repeat = loop.intake("repeat")
    loop.wait(lambda: loop.finished(repeat))
    assert loop.player.texts()[-2:] == ["remember this", "remember this"]
    assert loop.entry(repeat).repeats == loop.entry(echo).id


def test_explain_more_during_an_echo_uses_that_exchange(loop: Loop) -> None:
    loop.llm.answers.append("It means hello.")
    echo = loop.intake("echo", "Buongiorno a tutti. Come state oggi? Tutto bene qui.")
    loop.wait(lambda: loop.speaking("Come state"))
    explain = loop.intake("explain")
    loop.wait(lambda: loop.finished(explain))
    request = loop.llm.requests[0]
    assert request.action_type == "llm.explain"
    assert request.history and request.history[-1].request_id == echo
    assert request.history[-1].context is False  # neutral form for a non-LLM exchange
    assert "explain more" in request.command_prompt and "English" in request.command_prompt
    assert "request.replaced" in topics(loop, echo)


def test_explain_more_standalone_with_data(loop: Loop) -> None:
    echo = loop.intake("echo", "Grazie mille")
    loop.wait(lambda: loop.finished(echo))
    loop.llm.answers.append("Thanks a lot.")
    explain = loop.intake("explain", "what does mille mean")
    loop.wait(lambda: loop.finished(explain))
    request = loop.llm.requests[0]
    assert request.history[-1].request_id == echo
    assert '"what does mille mean"' in request.command_prompt


def test_llm_failure_is_an_error_response(loop: Loop) -> None:
    loop.llm.error = "llm_unavailable"
    rid = loop.intake("question", "anything")
    loop.wait(lambda: loop.finished(rid))
    assert loop.player.texts() == ["The language model is unavailable"]
    entry = loop.entry(rid)
    assert entry.status == "error" and entry.error is not None and entry.error.code == "llm_unavailable"


# --- text input (ARC-9) ---------------------------------------------------------------------------


def test_text_request_gives_the_same_result_without_output_resume(loop: Loop) -> None:
    rid = loop.text_request("echo", "typed text")
    loop.wait(lambda: loop.finished(rid))
    assert loop.player.texts() == ["typed text"]
    assert "output.resume" not in topics(loop, rid)


# --- scripts (CMD-13, CMD-26, section 6.6) --------------------------------------------------------


def write_script(tmp_path: Path, name: str, body: str) -> tuple[Path, str]:
    from tamakamo.commands.scripts import file_sha256

    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path, file_sha256(path)


def script_entry(sid: str, path: Path, sha: str, **extra: str) -> str:
    lines = [f"  - id: {sid}", f"    argv: ['{path.as_posix()}']", "    timeout_s: 20", f"    confirmed: {{sha256: {sha}}}"]
    lines += [f"    {k}: {v}" for k, v in extra.items()]
    return "\n".join(lines)


def script_command(cid: str, script: str, **params: object) -> dict:
    return {
        "id": cid, "title": cid.title(), "phrases": {"en": [cid.replace("_", " ")]},
        "data": {"language": "en", "mode": "optional"},
        "action": {"type": "script.run", "params": {"script": script, **params}},
    }  # fmt: skip


@pytest.fixture
def script_loop(tmp_path: Path, recording_bus) -> Loop:  # type: ignore[no-untyped-def]
    note, note_sha = write_script(tmp_path, "note.py", "import sys\nd = sys.stdin.read()\nprint('Saved: ' + d + '.')\nprint('Done.')\n")
    music, music_sha = write_script(tmp_path, "music.py", "import time\nprint('playing', flush=True)\ntime.sleep(30)\n")
    fail, fail_sha = write_script(tmp_path, "fail.py", "import time, sys\nprint('working.', flush=True)\ntime.sleep(0.8)\nsys.exit(2)\n")
    scripts = "\n".join([
        script_entry("note", note, note_sha, output_language="en"),
        script_entry("music", music, music_sha, output="show"),
        script_entry("fail", fail, fail_sha, output_language="en"),
    ])  # fmt: skip
    commands = [
        script_command("add_note", "note"),
        script_command("play_music", "music", run="background", if_running="restart"),
        script_command("play_music_once", "music", run="background"),
        script_command("slow_fail", "fail"),
        script_command("fail_later", "fail", run="background"),
    ]
    lp = make_loop(tmp_path, recording_bus, extra_commands=commands, scripts=scripts)
    yield lp
    lp.close()


def test_foreground_script_speaks_its_lines_with_data_on_stdin(script_loop: Loop) -> None:
    rid = script_loop.intake("add_note", "buy milk & bread; now")
    script_loop.wait(lambda: script_loop.finished(rid), 30)
    assert script_loop.player.texts() == ["Saved: buy milk & bread; now.", "Done."]
    assert [e.stage for e in script_loop.events("request.stage") if e.request_id == rid][1] == "script"
    assert script_loop.entry(rid).status == "done"


def test_background_task_survives_a_new_command_and_stop(script_loop: Loop) -> None:
    task = script_loop.intake("play_music")
    script_loop.wait(lambda: any(e.task_id == task and e.state == "running" for e in script_loop.events("task.state")), 30)
    script_loop.wait(lambda: script_loop.finished(task))
    echo = script_loop.intake("echo", "still here")
    script_loop.wait(lambda: script_loop.finished(echo))
    script_loop.intake("stop", intake_cue=False)
    script_loop.wait(lambda: any(e.standard == "stopped" for e in script_loop.events("result.say")))
    assert [t.task_id for t in script_loop.dispatcher.tasks()] == [task]
    assert script_loop.runner.is_running("music")
    assert not [e for e in script_loop.events("result.say") if e.request_id == task]  # never spoken
    script_loop.dispatcher.stop_task(task)
    script_loop.wait(lambda: any(e.task_id == task and e.state == "interrupted" for e in script_loop.events("task.state")), 15)
    assert script_loop.entry(task).status == "interrupted"


def test_a_background_task_that_fails_later_reports_it_afterwards(script_loop: Loop) -> None:
    """AC-20: the request ends at the start; the later non-zero exit is a deferred script_failed and
    history keeps the task's end status."""
    task = script_loop.intake("fail_later")
    script_loop.wait(lambda: script_loop.finished(task))
    assert script_loop.entry_or_none(task) is None or script_loop.entry(task).status != "error"  # still running
    script_loop.wait(lambda: any(e.task_id == task and e.state == "error" for e in script_loop.events("task.state")), 30)
    assert [e.code for e in script_loop.events("task.state") if e.task_id == task and e.state == "error"] == ["script_failed"]
    script_loop.wait(lambda: any(e.request_id == task and e.standard == "script_failed" for e in script_loop.events("result.say")), 15)
    script_loop.wait(lambda: script_loop.entry(task).status == "error")


def test_if_running_refuse_and_restart(script_loop: Loop) -> None:
    first = script_loop.intake("play_music_once")
    script_loop.wait(lambda: script_loop.runner.is_running("music"), 30)
    busy = script_loop.intake("play_music_once")
    script_loop.wait(lambda: any(e.standard == "busy" and e.request_id == busy for e in script_loop.events("result.say")))
    assert script_loop.entry_or_none(busy) is None  # busy is never recorded
    restart = script_loop.intake("play_music")
    script_loop.wait(lambda: any(e.task_id == first and e.state == "interrupted" for e in script_loop.events("task.state")), 15)
    script_loop.wait(lambda: any(e.task_id == restart and e.state == "running" for e in script_loop.events("task.state")), 15)
    assert len(script_loop.runner.running()) == 1


def test_a_muted_script_reports_its_error_after_the_answer(script_loop: Loop) -> None:
    script = script_loop.intake("slow_fail")
    script_loop.wait(lambda: "working." in script_loop.player.texts(), 30)
    echo = script_loop.intake("echo", "new answer first")
    script_loop.wait(lambda: any(e.request_id == script and e.standard == "script_failed" for e in script_loop.events("result.say")), 30)
    deferred = [e for e in script_loop.events("result.say") if e.request_id == script and e.standard]
    assert deferred[0].deferred is True
    script_loop.wait(lambda: "The script finished with an error" in script_loop.player.texts(), 15)
    texts = script_loop.player.texts()
    assert texts.index("new answer first") < texts.index("The script finished with an error")
    assert script_loop.entry(script).status == "error"
    assert script_loop.entry(echo).status == "done"


def test_stop_kills_a_foreground_script_without_an_error(script_loop: Loop) -> None:
    rid = script_loop.intake("slow_fail")
    script_loop.wait(lambda: script_loop.runner.is_running("fail"), 30)
    script_loop.manual_stop("ui")
    script_loop.wait(lambda: not script_loop.runner.is_running("fail"), 15)
    script_loop.dispatcher.wait_idle(5)
    assert script_loop.entry(rid).status == "interrupted"
    assert not any(e.standard == "script_failed" for e in script_loop.events("result.say"))


def test_exit_ends_background_tasks(script_loop: Loop) -> None:
    task = script_loop.intake("play_music")
    script_loop.wait(lambda: script_loop.runner.is_running("music"), 30)
    script_loop.manual_stop("exit")
    script_loop.wait(lambda: any(e.task_id == task and e.state == "interrupted" for e in script_loop.events("task.state")), 15)
    assert not any(e.standard == "stopped" for e in script_loop.events("result.say"))


# --- responses and cues (AC-14, RSP-1, RUN-3) ------------------------------------------------------------


def test_responses_use_the_primary_output_language_and_a_cue_without_a_voice(loop: Loop) -> None:
    loop.sink._primary = lambda: "de"  # type: ignore[method-assign]
    loop.sink._voice_for = lambda language: {"de": "voice-de", "en": "voice-en"}.get(language)  # type: ignore[method-assign]
    loop.intake(None)
    loop.wait(lambda: loop.player.texts() == ["Befehl nicht erkannt"])  # the shipped German text (stage 4)
    cues = loop.player.cues()
    loop.sink._voice_for = lambda language: None  # type: ignore[method-assign]
    loop.intake(None)
    loop.wait(lambda: loop.player.cues() >= cues + 2)  # the listening cue, then the response as a cue
    assert loop.player.texts() == ["Befehl nicht erkannt"]


def test_the_listening_cue_sounds_in_silence_only_and_intake_closed_on_both(loop: Loop) -> None:
    names: list[str] = []
    queue = loop.sink._queue_cue
    loop.sink._queue_cue = lambda setting, name: (names.append(name), queue(setting, name))[1]  # type: ignore[method-assign]
    quiet = loop.intake("echo", "in silence")
    loop.wait(lambda: loop.finished(quiet))
    assert names == ["listening", "intake_closed"]
    loop.llm.answers.append(LONG)
    loop.intake("question", "long one")
    loop.wait(lambda: loop.speaking("Second sentence"))
    names.clear()
    barge = loop.intake("echo", "barge in")
    loop.wait(lambda: loop.finished(barge))
    assert names == ["intake_closed"]  # no listening cue over the app's own speech (RUN-3)
