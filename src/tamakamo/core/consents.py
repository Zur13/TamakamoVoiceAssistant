# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Consents to online providers (ARC-10), kept in ``consents.json`` in the settings folder.

The file is not part of ``settings.yaml`` (architecture 4.2: "online consents (consent store)"), so a
hand edit of the settings cannot grant one.
"""

import threading
from datetime import UTC, datetime
from pathlib import Path

from tamakamo.core.files import atomic_write_json, read_json


class FileConsentStore:
    """Contract ``ConsentStore``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def has(self, provider_id: str) -> bool:
        with self._lock:
            return provider_id in self._read()

    def grant(self, provider_id: str) -> None:
        with self._lock:
            consents = self._read()
            consents[provider_id] = {"at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
            atomic_write_json(self.path, {"version": 1, "consents": consents})

    def revoke(self, provider_id: str) -> None:
        with self._lock:
            consents = self._read()
            if consents.pop(provider_id, None) is not None:
                atomic_write_json(self.path, {"version": 1, "consents": consents})

    def _read(self) -> dict[str, dict[str, str]]:
        try:
            data = read_json(self.path, default={})
        except ValueError:
            return {}  # a broken file grants nothing
        consents = data.get("consents") if isinstance(data, dict) else None
        return dict(consents) if isinstance(consents, dict) else {}
