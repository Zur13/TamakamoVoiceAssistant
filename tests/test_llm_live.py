# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Live LLM checks against LM Studio (V2, ARC-15, LNG-7, LLM-14 (a)); outside the automatic build.

Set ``TAMAKAMO_TEST_LLM_MODEL`` to an LM Studio model key; LM Studio must be running locally. The tests
load the model through the app's own provider and leave it loaded (unload it in LM Studio afterwards).
The request sets are in ``tests/data/llm`` with the reference models they are measured on.
"""

import json
import os
import re
import threading
import time
from pathlib import Path

import pytest

from tamakamo.contracts.common import Answer, RequestData, Segment
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmRequest
from tamakamo.core.clock import CancelFlag
from tamakamo.core.consents import FileConsentStore
from tamakamo.core.registry import ProviderRegistry
from tamakamo.llm import LlmService, PromptBuilder, TagParser
from tamakamo.llm.providers import lmstudio

MODEL = os.environ.get("TAMAKAMO_TEST_LLM_MODEL", "")
DATA = Path(__file__).resolve().parent / "data" / "llm"
ROOT = Path(__file__).resolve().parents[1]
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
pytestmark = pytest.mark.skipif(not MODEL, reason="set TAMAKAMO_TEST_LLM_MODEL to an LM Studio model key")
CONTEXT = 8192


@pytest.fixture(scope="module")
def provider(tmp_path_factory):  # type: ignore[no-untyped-def]
    registry = ProviderRegistry(FileConsentStore(tmp_path_factory.mktemp("c") / "consents.json"), lambda: True)
    registry.register(lmstudio.DESCRIPTOR, lmstudio.make_factory(None))
    return registry.create("llm", "lmstudio", {"context_length": CONTEXT})


@pytest.fixture(scope="module")
def service(provider):  # type: ignore[no-untyped-def]
    svc = LlmService(provider, MODEL, CONTEXT)
    yield svc
    svc.close()


def request(text: str, *, prompt: str = "", language: str = "ru", action: str = "llm.answer",
            history: tuple[HistoryEntry, ...] = ()) -> LlmRequest:  # fmt: skip
    return LlmRequest(text, prompt, language, ("ru", "en", "it"), {}, {}, history, None, action)


def answer(service: LlmService, req: LlmRequest) -> list[tuple[str, str | None]]:
    out = []
    for delta in service.stream(req, CancelFlag()):
        assert delta.error is None, delta.error
        out.append((delta.text, delta.language))
    return out


def text_of(parts: list[tuple[str, str | None]]) -> str:
    return "".join(t for t, _ in parts)


# --- V2 -------------------------------------------------------------------------------------------


def test_v2_status_models_load_and_stream(provider, service) -> None:  # type: ignore[no-untyped-def]
    assert provider.status().state == "available"
    keys = [m.id for m in provider.models()]
    assert MODEL in keys
    started = time.monotonic()
    assert service.ensure_ready() is None
    loaded_after = time.monotonic() - started
    status = provider.status()
    assert status.model_loaded is not None
    first: float | None = None
    pieces = 0
    began = time.monotonic()
    for delta in service.stream(request("Назови столицу Италии одним словом."), CancelFlag()):
        assert delta.error is None
        if first is None:
            first = time.monotonic() - began
        pieces += 1
    print(f"\nload+warm-up {loaded_after:.1f} s, first piece {first:.2f} s, {pieces} pieces")
    assert first is not None and pieces >= 1


def test_cancel_closes_the_stream(service) -> None:  # type: ignore[no-untyped-def]
    cancel = CancelFlag()
    stream = service.stream(request("Расскажи подробно историю Римской империи в двадцати абзацах."), cancel)
    next(stream)
    threading.Timer(0.3, cancel.cancel).start()
    began = time.monotonic()
    for _ in stream:
        pass
    assert time.monotonic() - began < 3.0
    # the slot is free again: the next request runs at once
    assert text_of(answer(service, request("Скажи «да».")))


def real_input_tokens(system: str) -> int:
    """Input tokens LM Studio counts for a one-character request with this system prompt."""
    import urllib.request

    body = {"model": MODEL, "input": "x", "system_prompt": system, "store": False, "stream": False, "max_output_tokens": 1}
    req = urllib.request.Request("http://127.0.0.1:1234/api/v1/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})  # fmt: skip
    return int(json.loads(urllib.request.urlopen(req, timeout=120).read())["stats"]["input_tokens"])


@pytest.mark.parametrize("profile", [("ru", "en", "it"), ("en", "ru", "de", "it", "es", "fr"), ("fr", "de", "es")])
def test_service_prompt_fits_600_real_tokens(service, profile) -> None:  # type: ignore[no-untyped-def]
    """LLM-14: at most 600 tokens, measured with the model's tokenizer (minus a one-character baseline)."""
    from tamakamo.llm.prompt import prompt_token_bound

    assert service.ensure_ready() is None
    text = PromptBuilder().build(LlmRequest("x", "", profile[0], profile, {}, {}, (), None, "llm.answer"), True)
    tokens = real_input_tokens(text) - real_input_tokens(".")
    print(f"\n{profile}: {len(text)} chars, {tokens} real tokens, bound {prompt_token_bound(text)}")
    assert tokens <= 600
    assert prompt_token_bound(text) >= tokens  # the build check's bound is on the safe side


# --- the three commands ---------------------------------------------------------------------------


def builtin_prompts() -> dict[str, str]:
    from tamakamo.core.files import load_yaml_file

    return load_yaml_file(ROOT / "builtin" / "en.yaml").data["prompts"]


def test_question_translation_and_explain_more(service) -> None:  # type: ignore[no-untyped-def]
    capital = text_of(answer(service, request("What is the capital of Italy?", language="en")))
    assert "Rom" in capital, capital

    from tamakamo.core.template import Template

    names = {"from_language": "Italian", "to_language": "Russian", "answer_language": "Russian",
             "data": "Buongiorno, come stai?"}  # fmt: skip
    prompt = Template(builtin_prompts()["translate_explain"], allowed=set(names)).render(names)
    parts = answer(service, request("Buongiorno, come stai?", prompt=prompt, action="llm.translate"))
    languages = {lang for _, lang in parts if lang}
    assert "ru" in languages, parts
    assert CYRILLIC.search(text_of(parts))

    echo = HistoryEntry(
        id="e1", request_id="r1", t="2026-12-10T10:00:00Z", source="voice", command_id="echo", title="Echo",
        phrase="echo", data=RequestData("Buongiorno a tutti", "it"),
        answer=Answer((Segment("it", "Buongiorno a tutti"),)), status="done", complete=True, context=False,
    )  # fmt: skip
    explain = Template(builtin_prompts()["explain"], allowed={"answer_language"}).render({"answer_language": "Russian"})
    reply = text_of(answer(service, request("", prompt=explain, action="llm.explain", history=(echo,))))
    print(f"\ncapital: {capital!r}\nexplain: {reply[:200]!r}")
    assert CYRILLIC.search(reply)


# --- request sets ---------------------------------------------------------------------------------


def raw_answer(provider, req: LlmRequest, recognition_hint: bool) -> str:  # type: ignore[no-untyped-def]
    system = PromptBuilder().build(req, recognition_hint)
    return "".join(d.text for d in provider.chat(req, system, CancelFlag()) if not d.error)


def test_tag_set(provider, service) -> None:  # type: ignore[no-untyped-def]
    """LNG-7: no word spoken by a voice of another script; at least 70 % of answers lossless."""
    data = json.loads((DATA / "tag_set.json").read_text(encoding="utf-8"))
    assert service.ensure_ready() is None
    lossless, foreign_script, problems = 0, 0, []
    for item in data["requests"]:
        req = request(item["text"], language=data["answer_language"])
        raw = raw_answer(provider, req, recognition_hint=True)
        parser = TagParser(data["allowed_languages"], data["answer_language"])
        deltas = parser.parse(raw)
        foreign_script += sum(1 for d in deltas if d.language not in (None, "ru") and CYRILLIC.search(d.text))
        if not parser.violations:
            lossless += 1
        else:
            problems.append((item["id"], dict(parser.violations)))
    share = lossless / len(data["requests"])
    print(f"\ntag set on {MODEL}: lossless {lossless}/{len(data['requests'])} ({share:.0%}); problems {problems}")
    assert foreign_script == 0
    assert share >= 0.70


def test_recognition_set(provider, service) -> None:  # type: ignore[no-untyped-def]
    """LLM-14 (a): real recognition errors; the answer is useful and rarely mentions the correction."""
    data = json.loads((DATA / "recognition_set.json").read_text(encoding="utf-8"))
    correction = re.compile(data["correction_mentions"], re.IGNORECASE)
    assert service.ensure_ready() is None
    useful, mentioned, missed = 0, 0, []
    for item in data["requests"]:
        req = request(item["text"], language=data["answer_language"])
        raw = raw_answer(provider, req, recognition_hint=True)
        text = "".join(d.text for d in TagParser(data["allowed_languages"], "ru").parse(raw))
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in item["ok"]):
            useful += 1
        else:
            missed.append(item["id"])
        if correction.search(text):
            mentioned += 1
    n = len(data["requests"])
    print(f"\nrecognition set on {MODEL}: useful {useful}/{n}, correction mentioned {mentioned}/{n}, missed {missed}")
    assert useful >= 0.5 * n
    assert mentioned <= 0.25 * n
