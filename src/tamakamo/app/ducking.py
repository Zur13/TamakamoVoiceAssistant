# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Drives ``OtherAudio`` from the request flow (section 6.14, RUN-13, D30).

- **Start:** on ``input.state {command_window}`` (the wake phrase), unless already lowered or the mode is
  ``none``. Text requests never start it.
- **Device:** while lowered, an output device change (``audio.devices_changed``, ``settings.changed`` of
  ``audio.output_device``) calls ``lower`` again, which only updates the device set.
- **End:** ``restore`` once no intake is open, no request is unfinished (a ``request.stage`` without its
  ``request.finished``), nothing sounds, and this has lasted ``SETTLE_S``. Muted scripts and background
  tasks do not hold it: their requests have finished.
- **Exit:** ``close`` restores at once.
"""

import logging
import threading
from collections.abc import Callable
from typing import Any

from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import (
    AudioDevicesChanged,
    InputState,
    RequestFinished,
    RequestStageChanged,
    SettingsChanged,
    SpeechState,
)
from tamakamo.contracts.platform import OtherAudio

log = logging.getLogger(__name__)

SETTLE_S = 1.0


class DuckingDriver:
    def __init__(
        self,
        bus: EventBus,
        other: OtherAudio,
        setting: Callable[[str, Any], Any],
        app_device: Callable[[], str | None],
        settle_s: float = SETTLE_S,
    ) -> None:
        self._bus = bus
        self._other = other
        self._get = setting
        self._app_device = app_device
        self._settle = settle_s
        self._lock = threading.Lock()
        self._lowered = False
        self._intake_open = False
        self._open: set[str] = set()
        self._speaking = False
        self._timer: threading.Timer | None = None
        self._subscription: Any = None

    def start(self) -> None:
        self._subscription = self._bus.subscribe(
            "ducking",
            {
                "input.state": self._on_input,
                "request.stage": self._on_stage,
                "request.finished": self._on_finished,
                "speech.state": self._on_speech,
                "audio.devices_changed": self._on_devices,
                "settings.changed": self._on_settings,
            },
        )

    def close(self) -> None:
        if self._subscription is not None:
            self._subscription.cancel()
        with self._lock:
            self._cancel_timer()
            lowered, self._lowered = self._lowered, False
        if lowered:
            self._other.restore()

    @property
    def lowered(self) -> bool:
        return self._lowered

    # --- events -------------------------------------------------------------------------------------

    def _on_input(self, event: InputState) -> None:
        with self._lock:
            self._intake_open = event.state != "idle"
            start = event.state == "command_window" and not event.paused and not self._lowered
        if start:
            mode = str(self._get("audio.other_apps.mode", "duck"))
            if mode != "none":
                self._other.lower(mode, float(self._get("audio.other_apps.duck_level", 0.2)), self._app_device())
                with self._lock:
                    self._lowered = True
        self._check()

    def _on_stage(self, event: RequestStageChanged) -> None:
        if event.stage == "working":
            with self._lock:
                self._open.add(event.request_id)
        self._check()

    def _on_finished(self, event: RequestFinished) -> None:
        with self._lock:
            self._open.discard(event.request_id)
        self._check()

    def _on_speech(self, event: SpeechState) -> None:
        with self._lock:
            self._speaking = event.speaking
        self._check()

    def _on_devices(self, event: AudioDevicesChanged) -> None:
        if event.direction == "output":
            self._update_devices()

    def _on_settings(self, event: SettingsChanged) -> None:
        if any(key.startswith("audio.output_device") for key in event.keys):
            self._update_devices()

    def _update_devices(self) -> None:
        if self._lowered:
            self._other.lower(str(self._get("audio.other_apps.mode", "duck")),
                              float(self._get("audio.other_apps.duck_level", 0.2)), self._app_device())  # fmt: skip

    # --- the end of a request -----------------------------------------------------------------------

    def _check(self) -> None:
        with self._lock:
            quiet = self._lowered and not self._intake_open and not self._open and not self._speaking
            if not quiet:
                self._cancel_timer()
                return
            if self._timer is None:
                self._timer = threading.Timer(self._settle, self._settled)
                self._timer.daemon = True
                self._timer.start()

    def _settled(self) -> None:
        with self._lock:
            self._timer = None
            quiet = self._lowered and not self._intake_open and not self._open and not self._speaking
            if not quiet:
                return
            self._lowered = False
        self._other.restore()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
