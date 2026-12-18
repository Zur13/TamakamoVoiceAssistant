# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ports provided by ``platform``: all Windows-specific services (ARC-12)."""

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from tamakamo.contracts.events import AppPhase

# --- audio devices --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """A WASAPI endpoint. ``name`` is the full endpoint name, the key of device settings and ``echo.json``."""

    name: str
    kind: Literal["input", "output"]
    is_default: bool
    hostapi: str = "Windows WASAPI"
    channels: int = 0
    sample_rate: int = 0


class AudioStreamHolder(Protocol):
    """A module holding a PortAudio stream (the microphone source, the player)."""

    def close_streams(self) -> None: ...

    def reopen_streams(self) -> None: ...


class AudioHost(Protocol):
    """platform; the only owner of PortAudio initialisation (section 5.2, "PortAudio owner").

    Lock order: ``lock`` first, then a holder's own lock. ``reinitialize`` holds ``lock`` while it
    calls the holders, so a holder that opens or closes a stream, or asks for a device, takes ``lock``
    before its own lock; the other order deadlocks with a device change.
    """

    lock: AbstractContextManager[Any]
    """Re-entrant; held while PortAudio restarts and while a holder opens or closes a stream."""

    def devices(self) -> list[AudioDeviceInfo]:
        """WASAPI endpoints and defaults."""
        ...

    def device_index(self, kind: Literal["input", "output"], name: str | None) -> tuple[int, str, bool] | None:
        """PortAudio index, full endpoint name and ``is_default`` of a WASAPI endpoint: by exact full
        name, or the Windows default with ``name`` None; None while it is not listed. Valid until the
        next ``reinitialize``."""
        ...

    def output_form(self, name: str) -> str:
        """The kind of playback endpoint ``name`` ("speakers", "headphones", "headset", "display" ...);
        empty when Windows does not say."""
        ...

    def subscribe(self, holder: AudioStreamHolder) -> None: ...

    def reinitialize(self) -> None:
        """Holders close their streams, PortAudio restarts, holders reopen; then ``audio.devices_changed``."""
        ...


# --- other apps' sound ----------------------------------------------------------------------------

OtherAudioMode = Literal["duck", "pause"]


class OtherAudio(Protocol):
    """platform -> app, ui (RUN-13, D30, section 6.14)."""

    def lower(self, mode: OtherAudioMode, duck_level: float, app_device: str | None) -> None:
        """Duck or pause; saves the originals to ``ducking.json`` first. While lowered a call only
        updates ``app_device`` (the endpoint the player uses if it is not the Windows default)."""
        ...

    def restore(self) -> None:
        """Volumes back, except those the user changed; paused media played again."""
        ...

    def recover(self) -> None:
        """At start: restore volumes left in ``ducking.json`` after a crash."""
        ...

    def last_error(self) -> str | None: ...


# --- processes ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Limits:
    """Limits of a child process. ``timeout_s`` None: no time limit (a background run by default)."""

    timeout_s: float | None = None
    max_line_bytes: int = 65536


class ProcessHandle(Protocol):
    """A started child process inside its own Job object."""

    @property
    def pid(self) -> int: ...

    def stdout_lines(self) -> Iterator[str]:
        """Decoded UTF-8 lines as they arrive; ends when the stream closes."""
        ...

    def stderr_lines(self) -> Iterator[str]: ...

    def write_stdin(self, data: bytes) -> None: ...

    def close_stdin(self) -> None: ...

    def kill_tree(self) -> None:
        """End the whole process tree through the Job object."""
        ...

    def wait(self, timeout: float | None = None) -> int | None:
        """Exit code, or None if still running after ``timeout``."""
        ...


class ProcessRunner(Protocol):
    """platform -> commands (scripts), input (GPU probe). No shell; never elevated (CMD-12, CMD-14)."""

    def start(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        stdin: bytes | None,
        limits: Limits,
    ) -> ProcessHandle: ...


# --- Windows services -----------------------------------------------------------------------------


class CredentialStore(Protocol):
    """Windows Credential Manager (LLM-10); secrets never go to settings files or the log."""

    def get(self, key: str) -> str | None: ...

    def set(self, key: str, secret: str) -> None: ...

    def delete(self, key: str) -> None: ...


@dataclass(frozen=True, slots=True)
class SystemCheckItem:
    """One line of the system check (FRS-2): ``status`` ``ok``, ``warning`` or ``failed``.

    ``advice`` is a locale key (``system.advice.*``), never English text (NFR-8); ``values`` are the
    measured facts the page shows and the advice text substitutes. Only ``failed`` blocks the wizard.
    """

    id: str
    status: Literal["ok", "warning", "failed"]
    advice: str | None = None
    values: Mapping[str, str | int | float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """An NVIDIA GPU as the driver reports it; ``arch`` like ``sm_120``."""

    name: str
    driver: str
    arch: str
    vram_total_mib: int
    vram_free_mib: int


class SystemProbe(Protocol):
    def check(self) -> list[SystemCheckItem]: ...

    def gpu(self) -> GpuInfo | None:
        """The first NVIDIA GPU, or None; feeds the GPU probe's driver version (DL-8)."""
        ...


class Tray(Protocol):
    def show_state(self, state: AppPhase) -> None: ...

    def confirm(self, text: str) -> bool:
        """Native confirmation, used for exit while background tasks run."""
        ...


class Hotkeys(Protocol):
    def bind(self, action: str, combination: str) -> str | None:
        """Register a global hotkey; returns the reason it was refused, else None (FRS-15)."""
        ...


@dataclass(frozen=True, slots=True)
class AutostartState:
    """Read from Windows each time (D25). ``reason`` explains "off": ``disabled_by_user``, ``no_entry``."""

    enabled: bool
    reason: str | None = None


class Autostart(Protocol):
    def state(self) -> AutostartState: ...

    def set(self, enabled: bool) -> None: ...
