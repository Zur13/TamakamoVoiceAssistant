# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LlmService`` (D20, LLM-7, LLM-8, LLM-11): the only way other modules reach the LLM.

Per request (``stream``): wait for the request slot, build the service prompt (``PromptBuilder``),
make sure the model is ready (``LlmProvider.ensure_ready`` at the first request, after a model or
provider change, and again when the model was unloaded meanwhile), trim the history (HIS-5), call
the provider and pass its raw text through a ``TagParser``. Failures never raise: they end the stream
with ``LlmDelta(error=...)`` (``llm_unavailable``, ``llm_timeout``, ``llm_empty``,
``context_too_long``). A cancelled stream ends without an error.

**One request at a time** (LLM-7). A second stream *waits* for the first one to end; it is not
refused. ``commands`` has no queue (D17): a new request arrives only when the previous one is being
replaced or stopped, and its cancellation closes the provider stream at once, so the wait is short.
The wait ends early when the new request is cancelled; it gives ``llm_timeout`` after
``wait_timeout`` seconds, not counting time spent loading the model (a load cannot be aborted, and
the next request needs the model anyway). A cancelled request whose model is still loading returns at
once; the load finishes in the background and holds the slot until then.

**``llm.first_token``.** The service publishes ``LlmFirstToken(request_id)`` on the bus given to
its constructor when the first text of an answer arrives from the provider. The request id comes from
the keyword argument ``stream(req, cancel, request_id=...)`` (or from a ``request_id`` attribute of
the request, should the contract add one); without a bus or a request id nothing is published.

**Cancellation.** ``cancel`` (the action's ``CancelToken``) is linked to an inner token that the
provider watches; with a bus, ``request.cancel`` (that request or all) and ``request.replaced`` for the
request id of the running stream cancel it too. The online rules (ARC-10) were applied by
``core.registry`` when the provider was created; the service uses the provider it is given.

No request or answer text is logged (SEC-3); log records carry codes, counts and lengths.
"""

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any, get_args

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.core import EventBus, Subscription
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.events import LlmFirstToken, RequestCancel, RequestReplaced
from tamakamo.contracts.llm import LlmDelta, LlmErrorCode, LlmProvider, LlmRequest, LlmStatus
from tamakamo.core.clock import CancelFlag
from tamakamo.llm.prompt import HINT_ACTION_TYPES, PromptBuilder, final_message
from tamakamo.llm.tags import TagParser
from tamakamo.llm.trim import trim_history

log = logging.getLogger(__name__)

LLM_ERROR_CODES: frozenset[str] = frozenset(get_args(LlmErrorCode))
DEFAULT_WAIT_TIMEOUT = 15.0

# LLM-14 (a): answers that mention a correction of the user's words are counted in the log.
_CORRECTION = re.compile(
    r"\b(?:did you mean|you (?:probably |likely |may have |might have )?meant|i think you meant"
    r"|misheard|recognition error|transcription error)\b"
    r"|(?:вы,? (?:наверное|вероятно|скорее всего|возможно),? имели в виду|вы имели в виду|ошибк\w* распознавания)",
    re.IGNORECASE,
)


def mentions_correction(text: str) -> bool:
    """True if an answer says it corrected the user's words (counted, never logged as text)."""
    return _CORRECTION.search(text) is not None


def error_code(exc: BaseException) -> LlmErrorCode:
    """The LLM error code of a provider failure: a ``ProviderError`` code that is an LLM code passes
    through, anything else is ``llm_unavailable``."""
    if isinstance(exc, ProviderError) and exc.code in LLM_ERROR_CODES:
        return exc.code  # type: ignore[return-value]
    return "llm_unavailable"


@dataclass
class _Ticket:
    """One holder of the slot; ``handed_over``: a model load left running owns it now."""

    handed_over: bool = False


class _Slot:
    """The request slot of LLM-7: one stream or model load at a time."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self.loading = False

    def acquire(self, cancel: CancelToken, timeout: float) -> bool | None:
        """True: acquired; False: timed out; None: cancelled while waiting."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._busy:
                if cancel.cancelled:
                    return None
                if self.loading:
                    deadline = time.monotonic() + timeout
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(min(remaining, 0.05))
            self._busy = True
            return True

    def release(self) -> None:
        with self._cond:
            self._busy = False
            self.loading = False
            self._cond.notify_all()


class LlmService:
    """Implements the ``LlmService`` port over one ``LlmProvider``. Thread-safe.

    ``commands`` builds it in ``app`` and calls ``precheck`` before replacement and ``stream`` from the
    action's thread; ``app`` calls ``ensure_ready`` at start on a worker thread, ``set_model`` when
    ``llm.model`` changes and ``set_provider`` when the provider is created again with new settings.
    """

    def __init__(
        self,
        provider: LlmProvider,
        model_id: str,
        context_length: int,
        *,
        recognition_hint: Callable[[], bool] = lambda: True,
        bus: EventBus | None = None,
        prompt: PromptBuilder | None = None,
        wait_timeout: float = DEFAULT_WAIT_TIMEOUT,
    ) -> None:
        self._provider = provider
        self._model = model_id
        self._context_length = int(context_length)
        self._recognition_hint = recognition_hint
        self._bus = bus
        self._prompt = prompt or PromptBuilder()
        self._wait_timeout = wait_timeout
        self._state = threading.Lock()
        self._slot = _Slot()
        self._ready_for: tuple[int, str] | None = None  # (id of provider, model) after ensure_ready
        self._active: tuple[str | None, CancelFlag] | None = None
        self._subscription: Subscription | None = None
        if bus is not None:
            self._subscription = bus.subscribe(
                "llm", {"request.cancel": self._on_cancel, "request.replaced": self._on_replaced}
            )

    # --- configuration --------------------------------------------------------------------------

    @property
    def prompt(self) -> PromptBuilder:
        """The service prompt, for the read-only view on the LLM page (LLM-12)."""
        return self._prompt

    @property
    def provider(self) -> LlmProvider:
        """The current provider, for the LLM page's model details (LLM-3)."""
        with self._state:
            return self._provider

    @property
    def model_id(self) -> str:
        with self._state:
            return self._model

    def set_model(self, model_id: str) -> None:
        """A new default model (LLM-3); the next request (or ``ensure_ready``) loads it."""
        with self._state:
            self._model = model_id
            self._ready_for = None

    def set_provider(self, provider: LlmProvider, context_length: int) -> None:
        """A provider created again with new settings (address, context length ...)."""
        with self._state:
            self._provider = provider
            self._context_length = int(context_length)
            self._ready_for = None

    def close(self) -> None:
        if self._subscription is not None:
            self._subscription.cancel()
            self._subscription = None

    # --- port -----------------------------------------------------------------------------------

    def status(self) -> LlmStatus:
        provider, _, _ = self._snapshot()
        try:
            return provider.status()
        except Exception as exc:  # noqa: BLE001 - no exception crosses the port
            log.warning("llm.status_failed %s", type(exc).__name__)
            return LlmStatus("not_running")

    def precheck(self, req: LlmRequest) -> LlmErrorCode | None:
        """``context_too_long`` when the request does not fit even without history (or "explain
        more" keeps no exchange); never calls the model."""
        provider, model, context_length = self._snapshot()
        message = final_message(req)
        if not message:
            return None
        system = self._prompt.build(req, self._hint())
        result = trim_history(req, system, message, self._effective_context(provider, model, context_length))
        return result.error

    def ensure_ready(self) -> LlmErrorCode | None:
        """Make sure the model is loaded and warmed up (LLM-5); blocks. For start-up and the LLM page."""
        flag = CancelFlag()
        acquired = self._slot.acquire(flag, self._wait_timeout)
        if not acquired:
            return "llm_timeout"
        ticket = _Ticket()
        try:
            provider, model, _ = self._snapshot()
            outcome = self._ready(provider, model, flag, ticket, force=True)
            return None if outcome == "cancelled" else outcome  # type: ignore[return-value]
        finally:
            if not ticket.handed_over:
                self._slot.release()

    def stream(self, req: LlmRequest, cancel: CancelToken, request_id: str | None = None) -> Iterator[LlmDelta]:
        """Stream the answer as tag-free ``LlmDelta`` pieces with languages; see the module docstring."""
        request_id = request_id or getattr(req, "request_id", None)
        inner = CancelFlag()
        cancel.on_cancel(inner.cancel)
        acquired = self._slot.acquire(inner, self._wait_timeout)
        if acquired is None:
            return
        if not acquired:
            log.warning("llm.busy_timeout")
            yield LlmDelta("", error="llm_timeout")
            return
        ticket = _Ticket()
        with self._state:
            self._active = (request_id, inner)
        try:
            yield from self._run(req, inner, request_id, ticket)
        finally:
            with self._state:
                self._active = None
            if not ticket.handed_over:
                self._slot.release()

    # --- internals ------------------------------------------------------------------------------

    def _snapshot(self) -> tuple[LlmProvider, str, int]:
        with self._state:
            return self._provider, self._model, self._context_length

    def _hint(self) -> bool:
        try:
            return bool(self._recognition_hint())
        except Exception:  # noqa: BLE001
            return True

    def _effective_context(self, provider: LlmProvider, model: str, setting: int) -> int:
        """The context length of the settings, or the smaller one the model is actually loaded with
        (a provider may offer ``loaded_context_length(model_id)``, answered from its cache)."""
        probe: Any = getattr(provider, "loaded_context_length", None)
        if callable(probe):
            try:
                actual = probe(model)
            except Exception:  # noqa: BLE001
                actual = None
            if isinstance(actual, int) and 0 < actual < setting:
                return actual
        return setting

    def _ready(
        self, provider: LlmProvider, model: str, cancel: CancelFlag, ticket: "_Ticket", force: bool = False
    ) -> str | None:
        """None when ready; an error code; or ``"cancelled"`` when the request was cancelled while
        the model was loading (the load then continues, owns the slot and releases it itself)."""
        if not model:
            log.warning("llm.no_model")
            return "llm_unavailable"
        try:
            status = provider.status()
        except Exception as exc:  # noqa: BLE001
            log.warning("llm.status_failed %s", type(exc).__name__)
            return "llm_unavailable"
        if status.state != "available":
            log.warning("llm.not_available state=%s", status.state)
            return "llm_unavailable"
        with self._state:
            ready = self._ready_for == (id(provider), model)
        if ready and status.model_loaded == model and not force:
            return None
        return self._load(provider, model, cancel, ticket)

    def _load(self, provider: LlmProvider, model: str, cancel: CancelFlag, ticket: "_Ticket") -> str | None:
        """``provider.ensure_ready`` on a worker thread, so that a cancelled request need not wait.

        Slot ownership: the caller holds the slot. If it is cancelled before the load ends, it hands
        the slot over (``ticket.handed_over``) and the worker releases it when the load ends; otherwise
        the caller keeps it. Exactly one of them releases it.
        """
        done = threading.Event()
        result: dict[str, str | None] = {}
        handover = threading.Lock()

        def work() -> None:
            started = time.monotonic()
            try:
                provider.ensure_ready(model)
                result["error"] = None
                with self._state:
                    if self._provider is provider and self._model == model:
                        self._ready_for = (id(provider), model)
            except Exception as exc:  # noqa: BLE001
                result["error"] = error_code(exc)
                log.warning("llm.ensure_ready_failed %s code=%s", type(exc).__name__, result["error"])
            log.info("llm.ensure_ready seconds=%.2f", time.monotonic() - started)
            with handover:
                done.set()
                self._slot.loading = False
                release = ticket.handed_over
            if release:
                self._slot.release()

        self._slot.loading = True
        threading.Thread(target=work, name="llm:load", daemon=True).start()
        while not done.wait(0.05):
            if cancel.cancelled:
                with handover:
                    if not done.is_set():
                        ticket.handed_over = True
                        return "cancelled"
        return result.get("error")

    def _run(
        self, req: LlmRequest, cancel: CancelFlag, request_id: str | None, ticket: "_Ticket"
    ) -> Iterator[LlmDelta]:
        provider, model, context_length = self._snapshot()
        hint = self._hint()
        system = self._prompt.build(req, hint)
        message = final_message(req)
        if not message:
            log.warning("llm.empty_request")  # an empty last message is never sent
            yield LlmDelta("", error="llm_empty")
            return
        outcome = self._ready(provider, model, cancel, ticket)
        if outcome == "cancelled" or cancel.cancelled:
            return
        if outcome is not None:
            yield LlmDelta("", error=outcome)  # type: ignore[arg-type]
            return
        trimmed = trim_history(req, system, message, self._effective_context(provider, model, context_length))
        if trimmed.error is not None:
            log.info("llm.refused code=%s", trimmed.error)
            yield LlmDelta("", error=trimmed.error)
            return
        sent = replace(req, user_text=message, command_prompt="", history=trimmed.history)
        parser = TagParser(
            req.allowed_languages, req.answer_language, req.command_script_voices, req.global_script_voices
        )
        log.info(
            "llm.request action=%s history=%d dropped=%d cut=%s hint=%s",
            req.action_type,
            len(trimmed.history),
            trimmed.dropped,
            trimmed.cut,
            hint and req.action_type in HINT_ACTION_TYPES,
        )
        error: LlmErrorCode | None = None
        first = True
        answer: list[str] = []
        chunks: Iterator[LlmDelta] | None = None
        try:
            chunks = provider.chat(sent, system, cancel)
            for delta in chunks:
                if cancel.cancelled:
                    break
                if delta.error is not None:
                    error = delta.error
                    break
                if not delta.text:
                    continue
                if first:
                    first = False
                    self._first_token(request_id)
                for out in parser.feed(delta.text):
                    answer.append(out.text)
                    yield out
        except Exception as exc:  # noqa: BLE001 - no exception crosses the port
            error = error_code(exc)
            log.warning("llm.chat_failed %s code=%s", type(exc).__name__, error)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001
                    log.debug("llm.close_failed %s", type(exc).__name__)
        if cancel.cancelled:
            log.info("llm.cancelled chars=%d", sum(map(len, answer)))
            return
        for out in parser.finish():
            answer.append(out.text)
            yield out
        text = "".join(answer)
        if parser.violations:
            log.info("llm.tag_violations %s", " ".join(f"{k}={v}" for k, v in sorted(parser.violations.items())))
        if hint and req.action_type in HINT_ACTION_TYPES and mentions_correction(text):
            log.info("llm.correction_mentioned")
        if error is not None:
            yield LlmDelta("", error=error)
            return
        if not text.strip():
            log.warning("llm.empty_answer")
            yield LlmDelta("", error="llm_empty")
            return
        log.info("llm.done chars=%d", len(text))

    def _first_token(self, request_id: str | None) -> None:
        if self._bus is not None and request_id:
            self._bus.publish(LlmFirstToken(request_id=request_id))

    def _on_cancel(self, event: RequestCancel) -> None:
        self._cancel_active(event.request_id, any_request=event.request_id is None)

    def _on_replaced(self, event: RequestReplaced) -> None:
        self._cancel_active(event.request_id, any_request=False)

    def _cancel_active(self, request_id: str | None, any_request: bool) -> None:
        with self._state:
            active = self._active
        if active is None:
            return
        active_id, flag = active
        if any_request or (active_id is not None and active_id == request_id):
            flag.cancel()
