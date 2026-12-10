# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``installed.json`` in the models folder (D9, DL-6, DL-8): it moves with the folder (INS-4).

Per component: state, revision, SHA-256 per downloaded file, installation time, and the SHA-256 and size
of every installed file (``content``) so "verify" can find damage after archives are deleted.
Also the GPU probe result with its versions.
"""

import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tamakamo.contracts.components import GpuProbeResult
from tamakamo.core.files import atomic_write_json, read_json

log = logging.getLogger(__name__)

FILE_NAME = "installed.json"
FORMAT_VERSION = 1


@dataclass
class InstalledRecord:
    state: str  # installed | damaged
    revision: str | None
    sha256: dict[str, str]
    installed_at: str
    content: dict[str, dict[str, Any]] = field(default_factory=dict)  # relative path -> {size, sha256}
    manual: bool = False


class InstalledDb:
    """Thread-safe access to ``installed.json``; every change is written at once, atomically."""

    def __init__(self, models_dir: Path) -> None:
        self.path = models_dir / FILE_NAME
        self._lock = threading.Lock()
        self._components: dict[str, InstalledRecord] = {}
        self._gpu_probe: GpuProbeResult | None = None
        self.load()

    def load(self) -> None:
        with self._lock:
            self._components, self._gpu_probe = {}, None
            try:
                data = read_json(self.path, default={})
            except (ValueError, OSError) as exc:
                log.warning("installed.json unreadable (%s); components will be checked again", type(exc).__name__)
                return
            if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
                return
            for cid, raw in (data.get("components") or {}).items():
                try:
                    self._components[cid] = InstalledRecord(**raw)
                except TypeError:
                    log.warning("installed.json: entry %s skipped", cid)
            probe = data.get("gpu_probe")
            if isinstance(probe, dict):
                try:
                    self._gpu_probe = GpuProbeResult(**probe)
                except TypeError:
                    self._gpu_probe = None

    def get(self, component_id: str) -> InstalledRecord | None:
        with self._lock:
            return self._components.get(component_id)

    def all(self) -> dict[str, InstalledRecord]:
        with self._lock:
            return dict(self._components)

    def put(self, component_id: str, record: InstalledRecord) -> None:
        with self._lock:
            self._components[component_id] = record
            self._save()

    def set_state(self, component_id: str, state: str) -> None:
        with self._lock:
            record = self._components.get(component_id)
            if record is not None and record.state != state:
                record.state = state
                self._save()

    def remove(self, component_id: str) -> None:
        with self._lock:
            if self._components.pop(component_id, None) is not None:
                self._save()

    def gpu_probe(self) -> GpuProbeResult | None:
        with self._lock:
            return self._gpu_probe

    def set_gpu_probe(self, result: GpuProbeResult) -> None:
        with self._lock:
            self._gpu_probe = result
            self._save()

    def _save(self) -> None:
        data: dict[str, Any] = {
            "version": FORMAT_VERSION,
            "components": {cid: asdict(r) for cid, r in sorted(self._components.items())},
        }
        if self._gpu_probe is not None:
            data["gpu_probe"] = asdict(self._gpu_probe)
        atomic_write_json(self.path, data)
