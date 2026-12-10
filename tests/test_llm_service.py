# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LlmService`` over the test provider (LLM-7, LLM-8, D20, HIS-5)."""

import logging
import threading
import time
from collections.abc import Iterable

import pytest
from fakes.llm import WAIT_FOR_CANCEL, FakeLlmProvider

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.events import LlmFirstToken, RequestCancel, RequestReplaced
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmDelta, LlmRequest, LlmStatus
from tamakamo.core.clock import CancelFlag
from tamakamo.llm.service import LlmService, mentions_correction
from tamakamo.llm.tags import join_deltas


def request(text: str = "tell me about the colosseum", **kw) -> LlmRequest:
    base = dict(
        user_text=text,
        command_prompt="",
        answer_language="ru",
        allowed_languages=("ru", "en", "it"),
        command_script_voices={},
        global_script_voices={},
    )
    base.update(kw)
    return LlmRequest(**base)  # type: ignore[arg-type]


def exchange(n: int, answer: str = "Ответ.") -> HistoryEntry:
    return HistoryEntry(
        id=f"e{n}", request_id=f"r{n}", t=f"2026-12-07T09:{n:02d}:00Z", source="voice", command_id="question",
        title="Question", phrase="question", data=RequestData(f"q{n}", "ru"),
        answer=Answer(segments=(Segment("ru", answer),)), status="done", complete=True, context=True,
    )  # fmt: skip


def collect(deltas: Iterable[LlmDelta]) -> list[LlmDelta]:
    return list(deltas)


def text_of(deltas: list[LlmDelta]) -> str:
    return "".join(d.text for d in deltas)


def errors_of(deltas: list[LlmDelta]) -> list[str]:
    return [d.error for d in deltas if d.error]


def consume_in_thread(service: LlmService, req: LlmRequest, cancel: CancelFlag, **kw) -> tuple[threading.Thread, list[LlmDelta]]:
    out: list[LlmDelta] = []

    def run() -> None:
        out.extend(service.stream(req, cancel, **kw))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


@pytest.fixture
def provider() -> FakeLlmProvider:
    return FakeLlmProvider()


@pytest.fixture
def service(provider: FakeLlmProvider) -> LlmService:
    return LlmService(provider, "test-model", 8192, wait_timeout=2.0)


# --- the answer -----------------------------------------------------------------------------------


def test_stream_gives_tag_free_text_with_languages(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say("<ru>Слово </ru><it>cia", "o</it><ru> значит привет.</ru>")
    deltas = collect(service.stream(request(), CancelFlag()))
    assert [(s.language, s.text) for s in join_deltas(deltas)] == [("ru", "Слово "), ("it", "ciao"), ("ru", " значит привет.")]
    assert not errors_of(deltas)
    record = provider.requests[0]
    assert record.system.startswith(service.prompt.environment())
    assert record.req.user_text == "tell me about the colosseum" and record.req.command_prompt == ""


def test_the_provider_gets_the_filled_prompt_and_the_trimmed_history(provider: FakeLlmProvider, service: LlmService) -> None:
    history = tuple(exchange(i) for i in range(5))
    req = request("buongiorno", command_prompt="Translate into Russian:\n\nbuongiorno", history=history)
    collect(service.stream(req, CancelFlag()))
    sent = provider.requests[0]
    assert sent.req.user_text == "Translate into Russian:\n\nbuongiorno" and sent.req.command_prompt == ""
    assert [e.id for e in sent.req.history] == ["e2", "e3", "e4"]
    assert sent.input.endswith("New request: Translate into Russian:\n\nbuongiorno")


def test_language_by_script_uses_the_request_settings(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say("Слово ciao")
    deltas = collect(service.stream(request(command_script_voices={"latin": "it"}), CancelFlag()))
    assert [(s.language, s.text) for s in join_deltas(deltas)] == [("ru", "Слово "), ("it", "ciao")]


# --- readiness (LLM-5, section 10) ----------------------------------------------------------------


def test_ensure_ready_at_the_first_request_only(provider: FakeLlmProvider, service: LlmService) -> None:
    collect(service.stream(request(), CancelFlag()))
    collect(service.stream(request(), CancelFlag()))
    assert provider.ready_calls == ["test-model"]


def test_model_unloaded_meanwhile_is_loaded_again(provider: FakeLlmProvider, service: LlmService) -> None:
    collect(service.stream(request(), CancelFlag()))
    provider.unload()
    deltas = collect(service.stream(request(), CancelFlag()))
    assert provider.ready_calls == ["test-model", "test-model"]
    assert text_of(deltas) == "OK"


def test_model_change_loads_the_new_model(provider: FakeLlmProvider, service: LlmService) -> None:
    collect(service.stream(request(), CancelFlag()))
    service.set_model("other-model")
    collect(service.stream(request(), CancelFlag()))
    assert provider.ready_calls == ["test-model", "other-model"]


def test_ensure_ready_at_start(provider: FakeLlmProvider, service: LlmService) -> None:
    assert service.ensure_ready() is None
    assert service.ensure_ready() is None  # forced: loads again
    assert provider.ready_calls == ["test-model", "test-model"]
    collect(service.stream(request(), CancelFlag()))
    assert len(provider.ready_calls) == 2


def test_provider_change(provider: FakeLlmProvider, service: LlmService) -> None:
    collect(service.stream(request(), CancelFlag()))
    second = FakeLlmProvider()
    second.say("<en>second</en>")
    service.set_provider(second, 4096)
    assert text_of(collect(service.stream(request(), CancelFlag()))) == "second"
    assert second.ready_calls == ["test-model"]


# --- failures never raise (LLM-8, contracts section 3) ---------------------------------------------


@pytest.mark.parametrize("state", ["not_running", "not_found"])
def test_server_not_available(provider: FakeLlmProvider, service: LlmService, state: str) -> None:
    provider.state = state
    deltas = collect(service.stream(request(), CancelFlag()))
    assert errors_of(deltas) == ["llm_unavailable"] and not provider.requests


def test_status_failure(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.fail_status = ConnectionError("down")
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == ["llm_unavailable"]
    assert service.status() == LlmStatus("not_running")


@pytest.mark.parametrize(
    ("failure", "code"),
    [(ProviderError("llm_unavailable", "out of memory"), "llm_unavailable"), (ProviderError("llm_timeout"), "llm_timeout"),
     (RuntimeError("boom"), "llm_unavailable")],
)  # fmt: skip
def test_ensure_ready_failure(provider: FakeLlmProvider, service: LlmService, failure: Exception, code: str) -> None:
    provider.fail_ready = failure
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == [code]
    assert service.ensure_ready() == code


@pytest.mark.parametrize(
    ("failure", "code"),
    [(ProviderError("llm_timeout"), "llm_timeout"), (ConnectionResetError(), "llm_unavailable"),
     (ProviderError("weird_code"), "llm_unavailable")],
)  # fmt: skip
def test_failure_during_the_answer_keeps_the_text_so_far(provider: FakeLlmProvider, service: LlmService, failure: Exception, code: str) -> None:
    provider.say("<en>Half an ", failure)
    deltas = collect(service.stream(request(), CancelFlag()))
    assert text_of(deltas) == "Half an "
    assert deltas[-1].error == code and errors_of(deltas) == [code]


def test_provider_error_delta_passes_through(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say("<en>x", LlmDelta("", error="llm_timeout"))
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == ["llm_timeout"]


@pytest.mark.parametrize("answer", [[], ["<ru></ru>"], ["  ", "\n"]])
def test_empty_answer(provider: FakeLlmProvider, service: LlmService, answer: list[str]) -> None:
    provider.say(*answer)
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == ["llm_empty"]


def test_empty_request_is_never_sent(provider: FakeLlmProvider, service: LlmService) -> None:
    assert errors_of(collect(service.stream(request("  "), CancelFlag()))) == ["llm_empty"]
    assert not provider.requests


def test_no_model_configured(provider: FakeLlmProvider) -> None:
    service = LlmService(provider, "", 8192)
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == ["llm_unavailable"]


# --- precheck and trimming (HIS-5) ----------------------------------------------------------------


def test_precheck(provider: FakeLlmProvider, service: LlmService) -> None:
    assert service.precheck(request()) is None
    assert service.precheck(request("x" * 20_000)) == "context_too_long"
    assert not provider.requests and not provider.ready_calls  # never calls the model


def test_context_too_long_without_calling_the_model(provider: FakeLlmProvider, service: LlmService) -> None:
    assert errors_of(collect(service.stream(request("x" * 20_000), CancelFlag()))) == ["context_too_long"]
    assert not provider.requests


def test_explain_without_a_fitting_exchange(provider: FakeLlmProvider) -> None:
    service = LlmService(provider, "test-model", 1200)  # 900 tokens: the prompt (~530) and 600 of answer do not fit
    explained = exchange(1, "Без точки " * 400)
    req = request("", command_prompt="Explain more. Reply in Russian.", history=(explained,), action_type="llm.explain")
    assert service.precheck(req) == "context_too_long"


def test_the_loaded_context_length_counts_when_smaller(provider: FakeLlmProvider) -> None:
    provider.context_length = 1000
    service = LlmService(provider, "test-model", 8192)
    assert service.precheck(request("x" * 1600)) is None  # the model is not loaded yet: the setting
    collect(service.stream(request(), CancelFlag()))
    assert service.precheck(request("x" * 1600)) == "context_too_long"


# --- cancellation and one request at a time (LLM-7) ------------------------------------------------


def test_cancel_ends_the_stream_without_error(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say("<en>first ", WAIT_FOR_CANCEL, "never")
    cancel = CancelFlag()
    thread, out = consume_in_thread(service, request(), cancel)
    assert provider.started.wait(2)
    time.sleep(0.05)
    cancel.cancel()
    thread.join(2)
    assert not thread.is_alive()
    assert text_of(out) == "first " and not errors_of(out)
    assert provider.cancel_seen.is_set()


def test_a_second_stream_waits_for_the_first(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say("<en>one</en>", WAIT_FOR_CANCEL)
    provider.say("<en>two</en>")
    first = CancelFlag()
    t1, out1 = consume_in_thread(service, request(), first)
    assert provider.started.wait(2)
    t2, out2 = consume_in_thread(service, request(), CancelFlag())
    time.sleep(0.3)
    assert len(provider.requests) == 1 and t2.is_alive()  # waiting, not refused
    first.cancel()  # replacement cancels the first request
    t1.join(2)
    t2.join(2)
    assert text_of(out1) == "one" and text_of(out2) == "two"
    assert provider.max_active == 1


def test_a_waiting_stream_can_be_cancelled(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.say(WAIT_FOR_CANCEL)
    first = CancelFlag()
    t1, _ = consume_in_thread(service, request(), first)
    assert provider.started.wait(2)
    second = CancelFlag()
    t2, out2 = consume_in_thread(service, request(), second)
    time.sleep(0.1)
    second.cancel()
    t2.join(1)
    assert not t2.is_alive() and out2 == []
    first.cancel()
    t1.join(2)


def test_waiting_too_long_gives_llm_timeout(provider: FakeLlmProvider) -> None:
    service = LlmService(provider, "test-model", 8192, wait_timeout=0.2)
    provider.say(WAIT_FOR_CANCEL)
    first = CancelFlag()
    t1, _ = consume_in_thread(service, request(), first)
    assert provider.started.wait(2)
    assert errors_of(collect(service.stream(request(), CancelFlag()))) == ["llm_timeout"]
    first.cancel()
    t1.join(2)


def test_cancel_while_the_model_loads_returns_at_once(provider: FakeLlmProvider, service: LlmService) -> None:
    provider.ready_delay = 0.6
    cancel = CancelFlag()
    thread, out = consume_in_thread(service, request(), cancel)
    time.sleep(0.15)
    started = time.monotonic()
    cancel.cancel()
    thread.join(2)
    assert time.monotonic() - started < 0.3 and out == []
    # the next request waits for the load to finish and does not load again
    deltas = collect(service.stream(request(), CancelFlag()))
    assert text_of(deltas) == "OK"
    assert provider.ready_calls == ["test-model"]


def test_bus_cancel_and_replacement_close_the_running_request(recording_bus, provider: FakeLlmProvider) -> None:
    service = LlmService(provider, "test-model", 8192, bus=recording_bus.bus)
    try:
        for event in (RequestCancel(by="key"), RequestCancel(by="ui", request_id="r-1"), RequestReplaced(request_id="r-1")):
            provider.started.clear()
            provider.say("<en>x ", WAIT_FOR_CANCEL)
            thread, out = consume_in_thread(service, request(), CancelFlag(), request_id="r-1")
            assert provider.started.wait(2)
            recording_bus.publish(RequestReplaced(request_id="other"))  # another request: no effect
            recording_bus.bus.flush()
            assert thread.is_alive()
            recording_bus.publish(event)
            thread.join(2)
            assert not thread.is_alive() and not errors_of(out), event
    finally:
        service.close()


def test_first_token_is_published_once_with_the_request_id(recording_bus, provider: FakeLlmProvider) -> None:
    service = LlmService(provider, "test-model", 8192, bus=recording_bus.bus)
    provider.say("<en>a", "b", "c</en>")
    collect(service.stream(request(), CancelFlag(), request_id="r-7"))
    collect(service.stream(request(), CancelFlag()))  # no request id: nothing published
    assert recording_bus.of("llm.first_token") == [LlmFirstToken(request_id="r-7")]
    service.close()


# --- privacy (SEC-3) and the log ------------------------------------------------------------------


def test_no_request_or_answer_text_in_the_log(caplog: pytest.LogCaptureFixture, provider: FakeLlmProvider, service: LlmService) -> None:
    caplog.set_level(logging.DEBUG, logger="tamakamo")
    provider.say("<ru>Секретный ответ</ru> <xx>bad</xx> Вы, наверное, имели в виду Колизей")
    history = (exchange(1, "Секретная история"),)
    collect(service.stream(request("secret colosseum question", history=history), CancelFlag()))
    provider.say("<en>partial", ProviderError("llm_unavailable", "x"))
    collect(service.stream(request("secret colosseum question"), CancelFlag()))
    messages = " ".join(r.getMessage() for r in caplog.records)
    for secret in ("Секрет", "secret", "colosseum", "Колизей", "bad", "partial"):
        assert secret not in messages
    assert "llm.tag_violations" in messages and "unknown_tag=2" in messages
    assert "llm.correction_mentioned" in messages


def test_correction_mentions() -> None:
    assert mentions_correction("You probably meant the Colosseum.")
    assert mentions_correction("Вы, наверное, имели в виду Колизей.")
    assert not mentions_correction("The Colosseum is in Rome.")
