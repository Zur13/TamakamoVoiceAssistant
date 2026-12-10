# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Component contracts (architecture 4.3, D8, D9, DL-1 ... DL-14)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.events import ComponentPhase

GpuProbeFailure = Literal["exception", "timeout", "crash"]


@dataclass(frozen=True, slots=True)
class GpuProbeResult:
    """Result of the data recogniser's GPU probe, stored in ``installed.json`` (DL-8).

    ``ok`` False comes with ``reason``. Versions identify when the probe must run again.
    """

    ok: bool
    at: str
    reason: GpuProbeFailure | None = None
    gpu: str | None = None
    arch: str | None = None
    ctranslate2: str | None = None
    cublas: str | None = None
    driver: str | None = None


class ComponentStore(Protocol):
    """components -> input, output, commands."""

    def path(self, component_id: str) -> Path | None:
        """Folder of an installed component; None: not installed."""
        ...

    def is_installed(self, component_id: str) -> bool: ...

    def gpu_probe(self) -> GpuProbeResult | None: ...

    def set_gpu_probe(self, result: GpuProbeResult) -> None: ...


@dataclass(frozen=True, slots=True)
class FetchResult:
    """A finished download: ``size`` and ``sha256`` were checked; ``resumed``: continued by ``Range``."""

    path: Path
    size: int
    sha256: str
    resumed: bool = False


class Downloader(Protocol):
    """The app's own downloader (D8): resume by ``Range``, size and SHA-256 checks; no unpacking.

    Raises ``ProviderError`` with ``check_failed``, ``too_large``, ``no_network``, ``host_unreachable``,
    ``http`` or ``cancelled`` inside ``components``; it never crosses to another module. On
    ``cancelled`` the partial file stays, so a later call resumes (pause, DL-3).
    """

    def fetch(
        self,
        url: str,
        dest: Path,
        *,
        sha256: str | None,
        max_size: int,
        progress: Callable[[int, int], None] | None = None,
        cancel: CancelToken | None = None,
    ) -> FetchResult:
        """``progress(done_bytes, total_bytes)`` after each chunk; ``cancel`` stops between chunks."""
        ...


@dataclass(frozen=True, slots=True)
class ComponentInfo:
    """One catalog component as the Components and Languages pages show it (DL-1, DL-2, DL-6, DL-12).
    ``languages`` are the app's language keys; ``hosts`` the download hosts; ``error`` the code of the
    last failed step; ``done_bytes`` the bytes downloaded so far while it downloads."""

    id: str
    kind: str
    engine: str
    languages: tuple[str, ...]
    download_bytes: int
    installed_bytes: int | None
    licence_class: str
    licence_spdx: str | None
    licence_source: str
    verified: bool
    recommended: bool
    obsolete: bool
    needs_confirmation: bool
    available: bool
    hosts: tuple[str, ...]
    state: ComponentPhase
    error: str | None = None
    grammar: bool | None = None
    note: str = ""


@dataclass(frozen=True, slots=True)
class PlanInfo:
    """What a download would do (DL-2, DL-5); ``reason`` when not ``ok``: ``unknown_component``,
    ``unavailable``, ``needs_confirmation``, ``models_dir_not_latin`` or ``no_space``."""

    ok: bool
    component_ids: tuple[str, ...]
    download_bytes: int
    needed_bytes: int
    free_bytes: int
    reason: str | None = None
    needs_confirmation: tuple[str, ...] = ()


class ComponentsAdmin(Protocol):
    """components -> ui: the Components page and the download step of the wizard (section 6.2).
    Nothing downloads before ``install``, which the page calls only after the user's confirmation."""

    def components(self) -> list[ComponentInfo]: ...

    def models_dir(self) -> str: ...

    def plan(self, component_ids: list[str], confirmed: list[str]) -> PlanInfo: ...

    def install(self, component_ids: list[str], confirmed: list[str]) -> PlanInfo: ...

    def pause(self, component_id: str) -> None: ...

    def resume(self, component_id: str) -> None: ...

    def cancel(self, component_id: str) -> None: ...

    def verify(self, component_id: str) -> ComponentPhase: ...

    def delete(self, component_id: str) -> None: ...
