# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Input sources ``voice`` and ``text`` (ARC-9, architecture 3.4) and ``InputAdmin``.

``voice`` = audio source + ``EchoStage`` + the selected audio pipeline. It publishes every ``Request``
as ``request.received``, the microphone state in ``input.state``, and runs the listening pause
(RUN-2): pausing ends an open intake with ``aborted: pause`` and closes the microphone; resuming
reopens it. A microphone break ends an open intake with ``aborted: mic`` (section 6.11).
"""

import itertools
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tamakamo.contracts.common import DeviceStatus, RequestData
from tamakamo.contracts.components import ComponentStore
from tamakamo.contracts.core import EventBus, ProviderRegistry
from tamakamo.contracts.events import CommandsChanged, InputState, PowerState, RequestReceived
from tamakamo.contracts.input import (
    CommandTest,
    EchoStatus,
    MicCheck,
    PhraseBook,
    Request,
    SampleTake,
    WakeCheck,
    WakeSample,
)
from tamakamo.contracts.llm import LlmService
from tamakamo.input.echo import EchoStage
from tamakamo.input.pipeline import Engines
from tamakamo.input.samples import SampleStore, judge, judge_level

log = logging.getLogger(__name__)


@dataclass
class InputContext:
    """``PipelineContext`` plus what ``phrase_command_data`` reads besides the contract."""

    phrases: PhraseBook
    components: ComponentStore | None
    providers: ProviderRegistry | None
    events: EventBus
    llm: LlmService | None
    language: Callable[[], str]
    trap_words_source: Callable[[], Sequence[str]]
    mic_state: Callable[[], str]
    engines: Callable[[], Engines]

    @property
    def command_language(self) -> str:
        return self.language()

    @property
    def trap_words(self) -> Sequence[str]:
        return self.trap_words_source()


class VoiceInput:
    """Input source ``voice`` and contract ``InputAdmin``."""

    def __init__(
        self,
        bus: EventBus,
        source: Any,
        echo: EchoStage,
        pipeline: Any,
        ctx: InputContext,
        samples: SampleStore | None = None,
        echo_setting: Callable[[], str] = lambda: "speex",
        echo_wanted: Callable[[], bool] | None = None,
    ) -> None:
        self._samples = samples
        self._echo_setting = echo_setting
        self._echo_wanted = echo_wanted or (lambda: str(echo_setting()) != "none")
        self._bus = bus
        self._source = source
        self._echo = echo
        self._pipeline = pipeline
        self._ctx = ctx
        self._paused = False
        self._lock = threading.Lock()
        self._subscription: Any = None
        self.mic = "ok"

    def start(self) -> None:
        self._subscription = self._bus.subscribe(
            "input", {"commands.changed": self._on_commands_changed, "power.state": self._on_power}
        )
        self._source.open()
        self._pipeline.start(self._echo, self._ctx, self._emit)

    def close(self) -> None:
        self._pipeline.stop("exit")
        self._source.close()
        if self._subscription is not None:
            self._subscription.cancel()

    # --- InputAdmin ---------------------------------------------------------------------------------

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            if paused == self._paused:
                return
            self._paused = paused
        if paused:
            self._pipeline.stop("pause")
            self._source.close()
            # The pipeline announces a pause only when it ends an open intake; while waiting for the wake
            # phrase it stops silently, so the pause is announced here (tray, main screen; RUN-1, RUN-2).
            self._bus.publish(InputState("idle", self.mic, True))  # type: ignore[arg-type]
        else:
            self._source.open()
            self._echo.reset()
            self._pipeline.start(self._echo, self._ctx, self._emit)

    @property
    def paused(self) -> bool:
        return self._paused

    def device(self) -> DeviceStatus:
        return self._source.status()

    def level(self) -> float | None:
        if self._paused or self.mic in ("lost", "busy"):
            return None
        return getattr(self._pipeline, "level_db", None)

    def reopen(self) -> None:
        """``audio.input_device`` changed: the microphone reopens on the new device (FRS-3)."""
        if self._paused:
            return  # the pause keeps the stream closed; resuming opens the new device
        self._source.close()
        self._source.open()
        self._echo.reset()

    # --- wake samples and the control check (FRS-7, SEC-7) -------------------------------------------

    def samples(self) -> list[WakeSample]:
        return self._samples.list() if self._samples is not None else []

    def record_sample(self, timeout_s: float = 15.0) -> SampleTake:
        if self._samples is None or self._paused or self.mic in ("lost", "busy"):
            return SampleTake(None, "not_listening")
        take, reason = self._pipeline.record_take(timeout_s)
        if take is None:
            return SampleTake(None, reason or "no_speech")
        sample, speech_s, level, refusal = judge(take)
        level_db = None if level is None else round(level, 1)
        if refusal is not None:
            return SampleTake(None, refusal, round(speech_s, 2), level_db)
        saved = self._samples.save(sample)
        self._reload_detectors()
        return SampleTake(saved, None, round(speech_s, 2), level_db)

    def delete_sample(self, sample_id: str) -> bool:
        deleted = self._samples is not None and self._samples.delete(sample_id)
        if deleted:
            self._reload_detectors()
        return deleted

    def delete_samples(self) -> int:
        count = self._samples.delete_all() if self._samples is not None else 0
        self._reload_detectors()
        return count

    def check_wake(self, seconds: float) -> WakeCheck:
        seconds = max(3.0, min(60.0, float(seconds)))
        if self._paused or self.mic in ("lost", "busy"):
            return WakeCheck(seconds, 0, {}, "not_listening")
        triggers, by_detector, reason = self._pipeline.count_triggers(seconds)
        return WakeCheck(seconds, triggers, by_detector, reason)

    def check_microphone(self, timeout_s: float = 15.0) -> MicCheck:
        if self._paused or self.mic in ("lost", "busy"):
            return MicCheck("not_listening")
        take, reason = self._pipeline.record_speech(timeout_s)
        if take is None:
            return MicCheck(reason or "no_speech")
        speech_s, level, peak, refusal = judge_level(take)
        log.info("microphone check: %s", refusal or "ok")
        return MicCheck(refusal, round(speech_s, 2), None if level is None else round(level, 1),
                        None if peak is None else round(peak, 1))  # fmt: skip

    def test_command(self, timeout_s: float = 15.0) -> CommandTest:
        if self._paused or self.mic in ("lost", "busy"):
            return CommandTest(None, None, "", 0.0, "not_listening")
        result, command_id, reason = self._pipeline.test_command(timeout_s)
        if result is None:
            return CommandTest(None, None, "", 0.0, reason or "no_speech")
        return CommandTest(command_id, result.phrase, result.heard, float(result.confidence), reason)

    def sample_audio(self, sample_id: str) -> Any:
        """A sample's audio for a preview through the app's player (never sent to a page)."""
        return self._samples.read(sample_id) if self._samples is not None else None

    def _reload_detectors(self) -> None:
        for detector in self._ctx.engines().detectors:
            reload = getattr(detector, "reload_samples", None)
            if reload is not None:
                reload()

    # --- echo canceller (D11) ------------------------------------------------------------------------

    def echo_status(self) -> EchoStatus:
        setting = str(self._echo_setting())
        running = self._echo.selected
        failed = self._echo_wanted() and not running
        return EchoStatus(setting, running, failed, round(self._echo.lag / 16.0, 1))

    def set_canceller(self, canceller: Any) -> None:
        self._echo.set_canceller(canceller)

    # --- events -------------------------------------------------------------------------------------

    def on_mic_state(self, state: str) -> None:
        """From the audio source: ok, lost, busy, no_signal (section 6.11)."""
        previous, self.mic = self.mic, state
        if state == previous:
            return
        log.info("microphone %s", state)
        if state in ("lost", "busy"):
            abort = getattr(self._pipeline, "abort", None)
            if abort is not None:
                abort("mic")
            self._echo.reset()
        self._bus.publish(InputState(getattr(self._pipeline, "state", "idle"), state, self._paused))  # type: ignore[arg-type]

    def _on_commands_changed(self, event: CommandsChanged) -> None:
        self._pipeline.reload()

    def _on_power(self, event: PowerState) -> None:
        if event.state == "suspend":
            abort = getattr(self._pipeline, "abort", None)
            if abort is not None:
                abort("mic")
        elif event.state == "resume":
            self._source.close()
            self._source.open()
            self._echo.reset()

    def _emit(self, request: Request) -> None:
        self._bus.publish(
            RequestReceived(
                request.request_id,
                request.source,
                request.command_id,
                request.data,
                request.aborted,
                request.speech_after_pause,
            )
        )


class TextInput:
    """Input source ``text`` (ARC-9): the same request without audio; neither pauses output nor ducks."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._ids = itertools.count(1)

    def submit(self, command_id: str, text: str | None, language: str | None) -> str:
        request_id = f"text-{next(self._ids)}"
        data = RequestData(text, language) if text else None
        self._bus.publish(RequestReceived(request_id, "text", command_id, data))
        return request_id


def builtin_trap_words(builtin_sets: Mapping[str, Any], extra: Sequence[str]) -> Callable[[str], list[str]]:
    """Trap words of a command language: the shipped list plus the setting's own (CMD-24)."""

    def words(language: str) -> list[str]:
        shipped = list((builtin_sets.get(language) or {}).get("trap_words", []))
        return shipped + [w for w in extra if w not in shipped]

    return words
