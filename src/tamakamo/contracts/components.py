# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Component contracts (architecture 4.3, D8, D9, DL-1 ... DL-14)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from tamakamo.contracts.common import CancelToken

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
