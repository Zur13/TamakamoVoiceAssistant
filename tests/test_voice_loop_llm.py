# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""commands + llm + output together: the real LlmService, PromptBuilder and TagParser over the test
provider (ARC-6, AC-11, LNG-7, section 6.9)."""

from pathlib import Path

import pytest

from fakes.llm import FakeLlmProvider
from tamakamo.llm import LlmService
from voice_loop import Loop, make_loop


@pytest.fixture
def setup(tmp_path: Path, recording_bus):  # type: ignore[no-untyped-def]
    provider = FakeLlmProvider()
    service = LlmService(provider, "test-model", 8192, bus=recording_bus.bus)
    loop = make_loop(tmp_path, recording_bus, llm_service=service)
    yield loop, provider
    loop.close()
    service.close()


def test_mixed_language_answer_is_spoken_with_a_voice_per_language(setup) -> None:  # type: ignore[no-untyped-def]
    loop, provider = setup
    provider.say("<en>Ciao means hello.</en> <ru>Привет значит hello.</ru>")
    rid = loop.intake("question", "what does ciao mean")
    loop.wait(lambda: loop.finished(rid))
    says = [(e.text, e.language) for e in loop.events("result.say") if e.request_id == rid and e.text]
    assert ("Ciao means hello.", "en") in says
    assert any(lang == "ru" and "Привет" in text for text, lang in says)
    assert "<ru>" not in "".join(t for t, _ in says)  # tags never reach output (rule 7)
    entry = loop.entry(rid)
    assert entry.status == "done" and "<" not in "".join(s.text for s in entry.answer.segments)
    first = [e for e in loop.events("llm.first_token") if e.request_id == rid]
    assert len(first) == 1


def test_every_request_holds_the_environment_part(setup) -> None:  # type: ignore[no-untyped-def]
    """AC-11: answer, explain more over a non-LLM exchange, with the neutral form."""
    loop, provider = setup
    echo = loop.intake("echo", "Grazie mille")
    loop.wait(lambda: loop.finished(echo))
    provider.say("<en>It means thanks a lot.</en>")
    explain = loop.intake("explain")
    loop.wait(lambda: loop.finished(explain))
    provider.say("<en>Rome.</en>")
    question = loop.intake("question", "capital of italy")
    loop.wait(lambda: loop.finished(question))
    assert len(provider.requests) == 2
    environment = provider.requests[0].system.split("\n\n")[0]
    assert "voice assistant" in environment.lower()
    for record in provider.requests:
        assert environment in record.system
    assert "User's request: Echo: Grazie mille" in provider.requests[0].input
    assert "Assistant's answer: Grazie mille" in provider.requests[0].input
