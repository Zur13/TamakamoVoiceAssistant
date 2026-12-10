# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``lmstudio`` against a local stand-in of LM Studio's ``/api/v1/*`` (no network, NFR-9)."""

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes.llm import FakeLmStudio, lm_model

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmModel, LlmRequest, LlmStatus
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.clock import CancelFlag
from tamakamo.core.registry import ProviderRegistry, validate_provider_settings
from tamakamo.llm.providers.lmstudio import (
    DESCRIPTOR,
    DownloadState,
    LmStudioProvider,
    is_local_address,
    lmstudio_installed,
    make_factory,
)
from tamakamo.llm.service import LlmService


class Credentials:
    def __init__(self, secrets: dict[str, str]) -> None:
        self.secrets = secrets

    def get(self, key: str) -> str | None:
        return self.secrets.get(key)

    def set(self, key: str, secret: str) -> None:
        self.secrets[key] = secret

    def delete(self, key: str) -> None:
        self.secrets.pop(key, None)


class NoConsents:
    def has(self, provider_id: str) -> bool:
        return False

    def grant(self, provider_id: str) -> None: ...

    def revoke(self, provider_id: str) -> None: ...


@pytest.fixture
def lm() -> Iterator[FakeLmStudio]:
    with FakeLmStudio() as server:
        yield server


def make(lm: FakeLmStudio, **settings) -> LmStudioProvider:
    values = {"address": lm.base, "context_length": 4096, "reasoning": False}
    values.update(settings)
    return LmStudioProvider(values, installed=lambda: True, chat_timeout=5.0)


def request(text: str = "hello", **kw) -> LlmRequest:
    base = dict(user_text=text, command_prompt="", answer_language="en", allowed_languages=("en", "ru"),
                command_script_voices={}, global_script_voices={})  # fmt: skip
    base.update(kw)
    return LlmRequest(**base)  # type: ignore[arg-type]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- descriptor and registration (section 5.3) ----------------------------------------------------


def test_descriptor_matches_the_architecture() -> None:
    assert (DESCRIPTOR.id, DESCRIPTOR.kind, DESCRIPTOR.api, DESCRIPTOR.locality) == ("lmstudio", "llm", API_VERSIONS["llm"], "local")
    assert DESCRIPTOR.capabilities == ("list_models", "load_model", "download_model", "stream", "reasoning_off")
    settings = {s.id: s for s in DESCRIPTOR.settings}
    assert [(s.id, s.kind) for s in DESCRIPTOR.settings] == [
        ("address", "string"), ("token", "secret"), ("context_length", "number"), ("reasoning", "flag"),
    ]  # fmt: skip
    assert settings["address"].default == "http://127.0.0.1:1234"
    assert settings["token"].optional and settings["context_length"].default == 8192 and settings["reasoning"].default is False
    values, errors = validate_provider_settings(DESCRIPTOR, {})
    assert not errors and values["address"] == "http://127.0.0.1:1234"
    assert DESCRIPTOR.requires_components == ()


def test_created_through_the_registry(lm: FakeLmStudio) -> None:
    registry = ProviderRegistry(NoConsents(), offline_only=lambda: True)  # a local provider needs no consent
    registry.register(DESCRIPTOR, make_factory(Credentials({"llm.lmstudio.token": "t0k"})))
    provider = registry.create("llm", "lmstudio", {"address": lm.base, "token": "llm.lmstudio.token"})
    assert isinstance(provider, LmStudioProvider) and provider.context_length == 8192
    provider.models()
    assert lm.state.requests[-1][3].get("Authorization") == "Bearer t0k"


def test_invalid_address_is_refused() -> None:
    with pytest.raises(ProviderError) as info:
        LmStudioProvider({"address": "ftp://host"})
    assert info.value.code == "invalid_settings"


# --- LLM-1: non-local address ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "local"),
    [("http://127.0.0.1:1234", True), ("http://localhost:1234", True), ("http://[::1]:1234", True),
     ("http://127.0.0.2", True), ("http://192.168.1.5:1234", False), ("https://llm.example.com", False),
     ("http://10.0.0.1", False), ("not a url", False)],
)  # fmt: skip
def test_non_local_addresses_are_flagged(address: str, local: bool) -> None:
    assert is_local_address(address) is local


def test_provider_reports_locality(lm: FakeLmStudio) -> None:
    assert make(lm).is_local
    assert not LmStudioProvider({"address": "http://192.168.1.5:1234"}).is_local


# --- status (LLM-2) and models (LLM-3) -------------------------------------------------------------


def test_status_available(lm: FakeLmStudio) -> None:
    assert make(lm).status() == LlmStatus("available", None)


def test_status_without_a_server() -> None:
    address = f"http://127.0.0.1:{free_port()}"
    assert LmStudioProvider({"address": address}, installed=lambda: True).status() == LlmStatus("not_running")
    assert LmStudioProvider({"address": address}, installed=lambda: False).status() == LlmStatus("not_found")


def test_status_with_a_refused_token_is_available(lm: FakeLmStudio) -> None:
    lm.state.token = "right"
    assert make(lm).status().state == "available"
    with pytest.raises(ProviderError):
        make(lm).models()


def test_lmstudio_installed_detection(tmp_path: Path) -> None:
    assert not lmstudio_installed({"USERPROFILE": str(tmp_path)})
    (tmp_path / ".lmstudio").mkdir()
    assert lmstudio_installed({"USERPROFILE": str(tmp_path)})
    programs = tmp_path / "pf"
    (programs / "LM Studio").mkdir(parents=True)
    assert lmstudio_installed({"PROGRAMFILES": str(programs)})


def test_models_are_language_models_only(lm: FakeLmStudio) -> None:
    lm.state.models.append(lm_model("big", max_context=131072, loaded=8192))
    models = make(lm).models()
    assert models == [LlmModel("test-model", "Test-Model", 32768, False), LlmModel("big", "Big", 131072, True)]
    details = {m.key: m for m in make(lm).model_details()}
    assert details["big"].loaded and details["big"].quantization == "Q4_K_M" and details["big"].size_bytes == 1000


# --- ensure_ready (LLM-5) ----------------------------------------------------------------------------


def test_ensure_ready_loads_with_the_explicit_context_length_and_warms_up(lm: FakeLmStudio) -> None:
    provider = make(lm, context_length=6000)
    provider.ensure_ready("test-model")
    load = [b for m, p, b, _ in lm.state.requests if p == "/api/v1/models/load"]
    assert load == [{"model": "test-model", "context_length": 6000, "echo_load_config": True}]  # no ttl
    warm = lm.state.chats(stream_only=False)
    assert len(warm) == 1 and warm[0]["store"] is False and warm[0]["max_output_tokens"] == 1
    assert provider.loaded_context_length("test-model") == 6000
    assert provider.status() == LlmStatus("available", "test-model")


def test_ensure_ready_uses_a_loaded_model(lm: FakeLmStudio) -> None:
    lm.state.models[0] = lm_model("test-model", loaded=2048)
    provider = make(lm)
    provider.ensure_ready("test-model")
    assert ("POST", "/api/v1/models/load") not in lm.state.paths()
    assert provider.loaded_context_length("test-model") == 2048


def test_ensure_ready_caps_the_context_at_the_model_maximum(lm: FakeLmStudio) -> None:
    lm.state.models[0] = lm_model("test-model", max_context=2048)
    make(lm, context_length=8192).ensure_ready("test-model")
    load = [b for m, p, b, _ in lm.state.requests if p == "/api/v1/models/load"]
    assert load[0]["context_length"] == 2048


@pytest.mark.parametrize("model", ["missing", "embed"])
def test_ensure_ready_refuses_unknown_and_embedding_models(lm: FakeLmStudio, model: str) -> None:
    with pytest.raises(ProviderError) as info:
        make(lm).ensure_ready(model)
    assert info.value.code == "llm_unavailable"


# --- chat ---------------------------------------------------------------------------------------------


def ready(lm: FakeLmStudio, **settings) -> LmStudioProvider:
    provider = make(lm, **settings)
    provider.ensure_ready("test-model")
    return provider


def test_chat_streams_server_sent_events(lm: FakeLmStudio) -> None:
    lm.state.say("<en>Hel", "lo</en>", " <ru>мир</ru>")
    deltas = list(ready(lm).chat(request(), "SYSTEM", CancelFlag()))
    assert [d.text for d in deltas] == ["<en>Hel", "lo</en>", " <ru>мир</ru>"]
    assert all(d.language is None and d.error is None for d in deltas)


def test_chat_request_body(lm: FakeLmStudio) -> None:
    history = (HistoryEntry(
        id="e1", request_id="r1", t="2026-12-07T09:00:00Z", source="voice", command_id="question", title="Question",
        phrase="question", data=RequestData("first", "en"), answer=Answer(segments=(Segment("en", "One."),)),
        status="done", complete=True, context=True,
    ),)  # fmt: skip
    list(ready(lm).chat(request("second", history=history, max_tokens=200), "SYSTEM", CancelFlag()))
    body = lm.state.chats()[-1]
    assert body == {
        "model": "test-model",
        "system_prompt": "SYSTEM",
        "input": "Previous question: first\nPrevious answer: One.\nNew request: second",
        "stream": True,
        "store": False,  # SEC-3: a test HTTP server sees store:false
        "max_output_tokens": 200,
    }
    assert "previous_response_id" not in body and "reasoning" not in body  # the model has no reasoning switch


@pytest.mark.parametrize(
    ("options", "default", "setting", "sent", "warning"),
    [(("off", "on"), "on", False, "off", False), (("off", "on"), "on", True, "on", False),
     (("low", "medium", "high"), "low", False, "low", True), (("low", "medium", "high"), "medium", True, "medium", False)],
)  # fmt: skip
def test_reasoning_switch(lm: FakeLmStudio, options, default, setting, sent, warning) -> None:
    lm.state.models[0] = lm_model("test-model", reasoning=options, reasoning_default=default)
    provider = ready(lm, reasoning=setting)
    list(provider.chat(request(), "S", CancelFlag()))
    assert lm.state.chats()[-1]["reasoning"] == sent
    assert lm.state.chats(stream_only=False)[0]["reasoning"] == sent  # the warm-up too
    assert provider.reasoning_warning("test-model") is warning


def test_token_from_the_credential_store(lm: FakeLmStudio) -> None:
    lm.state.token = "secret-token"
    provider = LmStudioProvider({"address": lm.base, "token": "ref"}, credentials=Credentials({"ref": "secret-token"}))
    provider.ensure_ready("test-model")
    list(provider.chat(request(), "S", CancelFlag()))
    assert all(h.get("Authorization") == "Bearer secret-token" for _, _, _, h in lm.state.requests)
    plain = make(lm)
    lm.state.token = None
    plain.models()
    assert "Authorization" not in lm.state.requests[-1][3]


def test_chat_without_ensure_ready_fails(lm: FakeLmStudio) -> None:
    with pytest.raises(ProviderError):
        list(make(lm).chat(request(), "S", CancelFlag()))


def test_http_error_from_chat(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.fail_chat = 500
    with pytest.raises(ProviderError) as info:
        list(provider.chat(request(), "S", CancelFlag()))
    assert info.value.code == "llm_unavailable"


def test_error_event_after_text(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.say("<en>partial")
    lm.state.error_event = True
    got = []
    with pytest.raises(ProviderError) as info:
        for delta in provider.chat(request(), "S", CancelFlag()):
            got.append(delta.text)
    assert got == ["<en>partial"] and info.value.code == "llm_unavailable"


def test_stream_cut_before_its_end(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.cut = True
    with pytest.raises(ProviderError) as info:
        list(provider.chat(request(), "S", CancelFlag()))
    assert info.value.code == "llm_unavailable"


def test_silence_gives_llm_timeout(lm: FakeLmStudio) -> None:
    provider = LmStudioProvider({"address": lm.base}, chat_timeout=0.3)
    provider.ensure_ready("test-model")
    lm.state.stall = 1.0
    with pytest.raises(ProviderError) as info:
        list(provider.chat(request(), "S", CancelFlag()))
    assert info.value.code == "llm_timeout"


def test_answer_without_streaming_is_accepted(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.plain_json = True
    lm.state.say("<en>whole</en>")
    assert [d.text for d in provider.chat(request(), "S", CancelFlag())] == ["<en>whole</en>"]


def test_cancel_closes_the_http_stream(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.say(*[f"piece{i} " for i in range(100)])
    lm.state.delay = 0.1
    cancel = CancelFlag()
    got: list[str] = []
    stream = provider.chat(request(), "S", cancel)
    got.append(next(stream).text)
    threading.Timer(0.05, cancel.cancel).start()
    started = time.monotonic()
    got.extend(d.text for d in stream)
    assert time.monotonic() - started < 1.0
    assert len(got) < 10
    assert lm.state.write_failed.wait(3)  # the server saw the connection closed


def test_cancel_while_blocked_before_the_first_event(lm: FakeLmStudio) -> None:
    provider = ready(lm)
    lm.state.stall = 3.0
    cancel = CancelFlag()
    threading.Timer(0.2, cancel.cancel).start()
    started = time.monotonic()
    assert list(provider.chat(request(), "S", cancel)) == []
    assert time.monotonic() - started < 1.5


# --- download (LLM-9) ---------------------------------------------------------------------------


def test_download(lm: FakeLmStudio) -> None:
    provider = make(lm)
    assert provider.download_model("qwen/qwen3-14b", "Q4_K_M") == DownloadState("downloading", "job_1", 2000, None)
    assert lm.state.requests[-1][2] == {"model": "qwen/qwen3-14b", "quantization": "Q4_K_M"}
    assert provider.download_status("job_1") == DownloadState("downloading", "job_1", 2000, 500)
    with pytest.raises(ProviderError):
        provider.download_status("unknown")


# --- through the service --------------------------------------------------------------------------


def test_service_over_lmstudio(lm: FakeLmStudio) -> None:
    lm.state.say("<en>The Colosseum</en>", "<ru> — амфитеатр.</ru>")
    service = LlmService(make(lm), "test-model", 4096)
    deltas = list(service.stream(request("what is the colosseum"), CancelFlag()))
    assert [(d.language, d.text) for d in deltas] == [("en", "The Colosseum"), ("ru", " — амфитеатр.")]
    body = lm.state.chats()[-1]
    assert body["store"] is False and body["system_prompt"].startswith(service.prompt.environment())
    assert body["input"] == "what is the colosseum"


def test_service_reports_a_stopped_server_and_recovers(lm: FakeLmStudio) -> None:
    address = f"http://127.0.0.1:{free_port()}"
    service = LlmService(LmStudioProvider({"address": address}, installed=lambda: True), "test-model", 4096)
    assert [d.error for d in service.stream(request(), CancelFlag())] == ["llm_unavailable"]
    service.set_provider(make(lm), 4096)  # LM Studio started again (LLM-8)
    assert [d.text for d in service.stream(request(), CancelFlag())] == ["OK"]
