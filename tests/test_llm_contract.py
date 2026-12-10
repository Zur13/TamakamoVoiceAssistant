# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract test suite of the provider kind ``llm`` (ARC-15, ARC-6, LLM-11) with AC-11.

The suite runs on any ``LlmProvider`` through a ``Harness``: the provider, how to script its next
answer, and the chat requests it received as (system prompt, request text). It runs here on the test
provider and on ``lmstudio`` against a local LM Studio stand-in. A new provider adds a harness to
``HARNESSES``. The live request sets of ARC-15 (24 tag requests, 16 recognition-error requests) run on
LM Studio models and are not part of this suite.
"""

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from fakes.llm import FAKE_DESCRIPTOR, ONLINE_DESCRIPTOR, FakeLlmProvider, FakeLmStudio

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.descriptors import ProviderDescriptor
from tamakamo.contracts.errors import ConsentRequiredError
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmDelta, LlmModel, LlmRequest, LlmStatus
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.clock import CancelFlag
from tamakamo.core.registry import ProviderRegistry, validate_provider_settings
from tamakamo.llm.prompt import RECOGNITION_HINT, PromptBuilder
from tamakamo.llm.providers.lmstudio import DESCRIPTOR as LMSTUDIO_DESCRIPTOR
from tamakamo.llm.providers.lmstudio import LmStudioProvider
from tamakamo.llm.service import LlmService

PROMPT = PromptBuilder()


@dataclass
class Harness:
    name: str
    descriptor: ProviderDescriptor
    provider: Any
    model: str
    script: Callable[[list[str]], None]  # the next answer, in pieces
    slow: Callable[[], None]  # the next answers stream slowly (for cancellation)
    received: Callable[[], list[tuple[str, str]]]  # (system prompt, request text) of each chat


def fake_harness() -> Iterator[Harness]:
    provider = FakeLlmProvider()

    def slow() -> None:
        provider.delay = 0.1

    yield Harness(
        "fake", FAKE_DESCRIPTOR, provider, "test-model",
        script=lambda pieces: provider.say(*pieces),
        slow=slow,
        received=lambda: [(r.system, r.input) for r in provider.requests],
    )  # fmt: skip


def lmstudio_harness() -> Iterator[Harness]:
    with FakeLmStudio() as server:
        provider = LmStudioProvider({"address": server.base, "context_length": 4096}, installed=lambda: True)

        def slow() -> None:
            server.state.delay = 0.1

        yield Harness(
            "lmstudio", LMSTUDIO_DESCRIPTOR, provider, "test-model",
            script=lambda pieces: server.state.say(*pieces),
            slow=slow,
            received=lambda: [(b.get("system_prompt", ""), b["input"]) for b in server.state.chats()],
        )  # fmt: skip


HARNESSES = {"fake": fake_harness, "lmstudio": lmstudio_harness}


@pytest.fixture(params=sorted(HARNESSES))
def h(request: pytest.FixtureRequest) -> Iterator[Harness]:
    yield from HARNESSES[request.param]()


def req(text: str = "what is the colosseum", **kw: Any) -> LlmRequest:
    base: dict[str, Any] = dict(
        user_text=text, command_prompt="", answer_language="ru", allowed_languages=("ru", "en", "it"),
        command_script_voices={}, global_script_voices={},
    )  # fmt: skip
    base.update(kw)
    return LlmRequest(**base)


def exchange(*, context: bool, title: str = "Question", data: str | None = "q", answer: str = "A.") -> HistoryEntry:
    return HistoryEntry(
        id=f"e-{title}", request_id="r", t="2026-12-07T09:00:00Z", source="voice", command_id=title.lower(),
        title=title, phrase=title.lower(), data=RequestData(data, "en") if data else None,
        answer=Answer(segments=(Segment("en", answer),)), status="done", complete=True, context=context,
    )  # fmt: skip


# --- descriptor (ARC-4, ARC-11) ---------------------------------------------------------------------


def test_descriptor(h: Harness) -> None:
    d = h.descriptor
    assert d.kind == "llm" and d.api == API_VERSIONS["llm"] and d.locality in ("local", "online")
    assert "stream" in d.capabilities
    assert len({s.id for s in d.settings}) == len(d.settings)
    _, errors = validate_provider_settings(d, {})
    assert not errors  # defaults are valid


def test_created_through_the_registry(h: Harness) -> None:
    class Consents:
        def has(self, provider_id: str) -> bool:
            return False

        def grant(self, provider_id: str) -> None: ...

        def revoke(self, provider_id: str) -> None: ...

    registry = ProviderRegistry(Consents(), offline_only=lambda: True)
    registry.register(h.descriptor, lambda settings: h.provider)
    assert registry.create("llm", h.descriptor.id, {}) is h.provider


def test_online_test_provider_is_never_created_without_consent() -> None:
    """ARC-10: a test online provider; ``core`` refuses it, the service never sees it."""
    created: list[object] = []

    class Consents:
        granted: set[str] = set()

        def has(self, provider_id: str) -> bool:
            return provider_id in self.granted

        def grant(self, provider_id: str) -> None:
            self.granted.add(provider_id)

        def revoke(self, provider_id: str) -> None:
            self.granted.discard(provider_id)

    consents = Consents()
    offline = [True]
    registry = ProviderRegistry(consents, offline_only=lambda: offline[0])
    registry.register(ONLINE_DESCRIPTOR, lambda s: created.append(s) or FakeLlmProvider())
    for granted, offline_only in ((False, True), (True, True), (False, False)):
        offline[0] = offline_only
        if granted:
            consents.grant(ONLINE_DESCRIPTOR.id)
        else:
            consents.revoke(ONLINE_DESCRIPTOR.id)
        with pytest.raises(ConsentRequiredError):
            registry.create("llm", ONLINE_DESCRIPTOR.id, {})
    assert created == []
    offline[0] = False
    consents.grant(ONLINE_DESCRIPTOR.id)
    assert isinstance(registry.create("llm", ONLINE_DESCRIPTOR.id, {}), FakeLlmProvider)


# --- the port ---------------------------------------------------------------------------------------


def test_status_and_models(h: Harness) -> None:
    status = h.provider.status()
    assert isinstance(status, LlmStatus) and status.state == "available"
    models = h.provider.models()
    assert models and all(isinstance(m, LlmModel) and m.max_context_length > 0 for m in models)
    assert len({m.id for m in models}) == len(models)
    assert h.model in {m.id for m in models}


def test_ensure_ready_loads_the_model(h: Harness) -> None:
    h.provider.ensure_ready(h.model)
    assert h.provider.status().model_loaded == h.model
    h.provider.ensure_ready(h.model)  # again: harmless
    assert {m.id: m.loaded for m in h.provider.models()}[h.model]


def test_chat_streams_the_raw_answer(h: Harness) -> None:
    h.provider.ensure_ready(h.model)
    h.script(["<en>Hel", "lo</en> ", "<ru>мир</ru>"])
    deltas = list(h.provider.chat(req("hi"), "SYSTEM PROMPT", CancelFlag()))
    assert all(isinstance(d, LlmDelta) and d.language is None and d.error is None for d in deltas)
    assert "".join(d.text for d in deltas) == "<en>Hello</en> <ru>мир</ru>"
    system, text = h.received()[-1]
    assert system == "SYSTEM PROMPT" and text == "hi"


def test_chat_ends_soon_after_cancel(h: Harness) -> None:
    h.provider.ensure_ready(h.model)
    h.slow()
    h.script([f"w{i} " for i in range(60)])
    cancel = CancelFlag()
    stream = h.provider.chat(req(), "S", cancel)
    first = next(stream)
    assert first.text == "w0 "
    threading.Timer(0.05, cancel.cancel).start()
    started = time.monotonic()
    rest = list(stream)
    assert time.monotonic() - started < 1.5 and len(rest) < 20


# --- through the service: AC-11 and LLM-14 ------------------------------------------------------------


@pytest.fixture
def service(h: Harness) -> Iterator[LlmService]:
    service = LlmService(h.provider, h.model, 4096)
    yield service
    service.close()


def run(service: LlmService, request: LlmRequest) -> list[LlmDelta]:
    return list(service.stream(request, CancelFlag()))


def test_ac11_every_request_holds_the_environment_part(h: Harness, service: LlmService) -> None:
    """AC-11: every request the test LLM provider receives, a translation and "explain more" included,
    holds the voice-assistant environment part of the service prompt (LLM-14 (e))."""
    translate = req("buongiorno", command_prompt="Translate the following text from Italian into Russian.\n\nbuongiorno",
                    action_type="llm.translate")  # fmt: skip
    explain_echo = req("", command_prompt="The user said \"explain more\". Reply in Russian.", action_type="llm.explain",
                       history=(exchange(context=False, title="Echo", data="hello world", answer="hello world"),))  # fmt: skip
    explain_llm = req("why", command_prompt="The user said \"explain more\" and added: \"why\". Reply in Russian.",
                      action_type="llm.explain", history=(exchange(context=True),))  # fmt: skip
    question = req(history=(exchange(context=True),))
    requests = [req(), question, translate, explain_echo, explain_llm]
    for request in requests:
        deltas = run(service, request)
        assert not [d.error for d in deltas if d.error]
    received = h.received()
    assert len(received) == len(requests)
    for system, _ in received:
        assert PROMPT.environment() in system


def test_lmc14_parts_per_command_type(h: Harness, service: LlmService) -> None:
    """LLM-14: a "question" with history has all five parts; a translation lacks (a)."""
    hint = PROMPT.section_text(RECOGNITION_HINT)
    run(service, req(history=(exchange(context=True, data="first question", answer="First answer."),)))
    run(service, req("ciao", command_prompt="Translate into Russian.\n\nciao", action_type="llm.translate"))
    (q_system, q_input), (t_system, t_input) = h.received()
    assert PROMPT.environment() in q_system and hint in q_system  # (e), (a)
    assert "one to three sentences" in q_system and "Answer in Russian" in q_system  # (b), (c)
    assert q_input == "Previous question: first question\nPrevious answer: First answer.\nNew request: what is the colosseum"  # (d)
    assert PROMPT.environment() in t_system and hint not in t_system
    assert t_input == "Translate into Russian.\n\nciao"


def test_explain_more_sends_the_neutral_form_for_another_command(h: Harness, service: LlmService) -> None:
    """CMD-21: during or after an "echo" answer the request holds that exchange in the neutral form."""
    explained = exchange(context=False, title="Echo", data="hello world", answer="hello world")
    run(service, req("", command_prompt="Explain more. Reply in Russian.", action_type="llm.explain", history=(explained,)))
    _, text = h.received()[-1]
    assert text == "User's request: Echo: hello world\nAssistant's answer: hello world\nNew request: Explain more. Reply in Russian."


def test_service_output_has_languages_and_no_tags(h: Harness, service: LlmService) -> None:
    h.script(["<ru>Слово </ru><it>ciao</it>", "<ru> значит привет.</ru>"])
    deltas = run(service, req())
    assert "".join(d.text for d in deltas) == "Слово ciao значит привет."
    assert {d.language for d in deltas} == {"ru", "it"}


def test_service_turns_an_empty_answer_into_llm_empty(h: Harness, service: LlmService) -> None:
    h.script(["<ru>", "</ru>"])
    assert [d.error for d in run(service, req()) if d.error] == ["llm_empty"]


def test_service_refuses_what_does_not_fit_without_calling_the_provider(h: Harness, service: LlmService) -> None:
    assert service.precheck(req("x" * 10_000)) == "context_too_long"
    assert [d.error for d in run(service, req("x" * 10_000))] == ["context_too_long"]
    assert h.received() == []
