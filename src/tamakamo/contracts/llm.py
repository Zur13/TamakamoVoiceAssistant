# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""LLM contracts (architecture 5.2 and 5.4, D20 ... D22, LLM-7, LLM-11).

Other modules use the LLM only through ``LlmService`` (LLM-11). ``LlmProvider`` is the provider kind
``llm``; v1 has one provider, ``lmstudio``.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.history import HistoryEntry

LlmErrorCode = Literal["llm_unavailable", "llm_timeout", "llm_empty", "context_too_long"]


@dataclass(frozen=True, slots=True)
class LlmRequest:
    """One LLM request of a command.

    ``command_prompt`` empty: ``user_text`` is the request. ``allowed_languages`` is the output
    profile (LNG-1, LNG-7). Script-voice maps go from a script name (``latin``, ``cyrillic``) to a
    language (LNG-13 steps 2 and 4). ``history`` is oldest first and may be empty (HIS-5).
    ``command_prompt`` arrives filled by ``commands`` (``{data}`` and the language names substituted);
    the service never parses it again.
    """

    user_text: str
    command_prompt: str
    answer_language: str
    allowed_languages: tuple[str, ...]
    command_script_voices: Mapping[str, str]
    global_script_voices: Mapping[str, str]
    history: tuple[HistoryEntry, ...] = ()
    max_tokens: int | None = None
    action_type: str = "llm.answer"
    """Selects the optional service prompt parts (the recognition hint is only for ``llm.answer`` and
    ``llm.explain``, section 5.4)."""
    request_id: str | None = None
    """The command request: ``llm.first_token`` and cancellation by ``request.cancel`` use it."""


@dataclass(frozen=True, slots=True)
class LlmDelta:
    """A piece of an answer stream.

    From the provider: raw text with tags, ``language`` None. From the service: text without tags,
    ``language`` by tags or by script (LNG-13); None for text no voice can speak (shown, not spoken).
    A delta with ``error`` ends the stream.
    """

    text: str
    language: str | None = None
    error: LlmErrorCode | None = None


LlmAvailability = Literal["not_found", "not_running", "available"]


@dataclass(frozen=True, slots=True)
class LlmStatus:
    state: LlmAvailability
    model_loaded: str | None = None


@dataclass(frozen=True, slots=True)
class LlmModel:
    """A language model the provider offers, with its maximum context length."""

    id: str
    title: str
    max_context_length: int
    loaded: bool = False


class LlmProvider(Protocol):
    """Provider kind ``llm`` (api 1). Optional capability ``download_model``."""

    def status(self) -> LlmStatus: ...

    def models(self) -> list[LlmModel]:
        """Language models only, each with its context length."""
        ...

    def ensure_ready(self, model_id: str) -> None:
        """Load with the explicit context length of the settings and warm up (LLM-5)."""
        ...

    def chat(self, req: LlmRequest, system: str, cancel: CancelToken) -> Iterator[LlmDelta]:
        """Stream an answer. ``system`` is the service prompt; ``req.history`` is already trimmed."""
        ...


class LlmService(Protocol):
    """llm -> commands; one request at a time (LLM-7)."""

    def stream(self, req: LlmRequest, cancel: CancelToken) -> Iterator[LlmDelta]: ...

    def precheck(self, req: LlmRequest) -> LlmErrorCode | None:
        """``context_too_long`` without calling the model; None when the request fits."""
        ...

    def status(self) -> LlmStatus: ...


@dataclass(frozen=True, slots=True)
class LlmModelDetails:
    """A model as the LLM page lists it (LLM-3)."""

    id: str
    title: str
    max_context_length: int
    loaded: bool
    reasoning_capable: bool
    size_bytes: int | None = None
    quantization: str | None = None
    params: str | None = None


@dataclass(frozen=True, slots=True)
class LlmTestResult:
    """The LLM page's test (LLM-4): the answer text, time to the first piece, total time and speed.
    ``error`` is an ``LlmErrorCode`` or ``empty``; ``hint`` a locale key suggesting a cause."""

    text: str
    first_piece_s: float | None
    total_s: float
    chars_per_s: float | None
    error: str | None = None
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class LlmSuggestion:
    """LNG-11: texts the LLM translated, by the caller's keys, for the user to confirm; nothing is
    applied here. ``error`` is an ``LlmErrorCode`` or ``llm_empty``."""

    texts: Mapping[str, str]
    error: str | None = None


class LlmAdmin(Protocol):
    """llm -> ui: the LLM page (LLM-2 ... LLM-6, LLM-12)."""

    def status(self) -> LlmStatus: ...

    def installed(self) -> bool:
        """LM Studio is installed on this computer (tells "not found" from "server off", LLM-2)."""
        ...

    def models(self) -> list[LlmModelDetails]: ...

    def is_local(self, address: str) -> bool: ...

    def reasoning_warning(self) -> bool:
        """The chosen model cannot turn reasoning off (LLM-6)."""
        ...

    def test(self, answer_language: str, languages: tuple[str, ...]) -> LlmTestResult:
        """A short request through the service, outside history; blocks (it may load the model)."""
        ...

    def suggest(self, texts: Mapping[str, str], source: str, target: str, kind: str) -> LlmSuggestion:
        """LNG-11: ``texts`` translated from ``source`` into ``target`` through the service, outside
        history; blocks. ``kind``: ``phrases`` (voice command phrases) or ``responses`` (spoken messages)."""
        ...

    def service_prompt(self, answer_language: str, languages: tuple[str, ...]) -> str:
        """The read-only service prompt as an ``llm.answer`` request gets it (LLM-12)."""
        ...
