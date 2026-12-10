# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LlmAdmin``: what the LLM page shows and tests (LLM-2 ... LLM-6, LLM-12).

It reads the current service and provider through callables, because ``app`` creates the provider again
when the address or the context length changes. The test is an ordinary request through the service, so
it waits its turn (LLM-7) and loads the model if needed (LLM-5); it never enters history.
"""

import logging
import time
from collections.abc import Callable
from typing import Any

from tamakamo.contracts.llm import LlmModelDetails, LlmRequest, LlmStatus, LlmTestResult
from tamakamo.core.clock import CancelFlag
from tamakamo.llm.providers.lmstudio import is_local_address, lmstudio_installed
from tamakamo.llm.service import LlmService

log = logging.getLogger(__name__)

TEST_TEXT = "Say hello and name the capital of France in one short sentence."
HINTS = {
    "llm_unavailable": "llm.hint.unavailable",
    "llm_timeout": "llm.hint.timeout",
    "context_too_long": "llm.hint.context",
}


class LlmPageAdmin:
    """Contract ``LlmAdmin``."""

    def __init__(
        self,
        service: Callable[[], LlmService | None],
        provider: Callable[[], Any],
        installed: Callable[[], bool] = lmstudio_installed,
    ) -> None:
        self._service = service
        self._provider = provider
        self._installed = installed

    def status(self) -> LlmStatus:
        service = self._service()
        return service.status() if service is not None else LlmStatus("not_running")

    def installed(self) -> bool:
        try:
            return bool(self._installed())
        except OSError:
            return False

    def models(self) -> list[LlmModelDetails]:
        provider = self._provider()
        details = getattr(provider, "model_details", None)
        if details is None:
            return []
        try:
            found = details()
        except Exception as exc:  # noqa: BLE001 - the page shows an empty list and the status
            log.info("llm model list unavailable (%s)", type(exc).__name__)
            return []
        return [LlmModelDetails(m.key, m.title, m.max_context_length, m.loaded, m.reasoning_capable,
                                m.size_bytes, m.quantization, m.params) for m in found]  # fmt: skip

    def is_local(self, address: str) -> bool:
        return is_local_address(address)

    def reasoning_warning(self) -> bool:
        provider, service = self._provider(), self._service()
        check = getattr(provider, "reasoning_warning", None)
        return bool(check and service is not None and service.model_id and check(service.model_id))

    def service_prompt(self, answer_language: str, languages: tuple[str, ...]) -> str:
        service = self._service()
        if service is None:
            return ""
        req = LlmRequest("", "", answer_language, languages, {}, {}, action_type="llm.answer")
        return service.prompt.build(req, True)

    def test(self, answer_language: str, languages: tuple[str, ...]) -> LlmTestResult:
        service = self._service()
        if service is None or not service.model_id:
            return LlmTestResult("", None, 0.0, None, "llm_unavailable", "llm.hint.no_model")
        req = LlmRequest(TEST_TEXT, "", answer_language, languages, {}, {}, action_type="llm.answer")
        start = time.monotonic()
        first: float | None = None
        pieces: list[str] = []
        error: str | None = None
        for delta in service.stream(req, CancelFlag()):  # a short request that runs to its end
            if delta.error is not None:
                error = delta.error
                break
            if delta.text and first is None:
                first = time.monotonic() - start
            pieces.append(delta.text)
        total = time.monotonic() - start
        text = "".join(pieces).strip()
        if error is None and not text:
            error = "llm_empty"
        hint = HINTS.get(error or "")
        if error == "llm_empty":
            hint = "llm.hint.reasoning" if self.reasoning_warning() else "llm.hint.empty"
        speed = None
        if first is not None and total - first > 0.05 and text:
            speed = round(len(text) / (total - first), 1)
        log.info("llm test: %s, first piece %s s", error or "ok", None if first is None else round(first, 2))
        return LlmTestResult(text, None if first is None else round(first, 2), round(total, 2), speed, error, hint)

