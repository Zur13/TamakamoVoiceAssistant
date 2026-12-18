# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What kind of device each playback endpoint is (``PKEY_AudioEndpoint_FormFactor``), from Core Audio."""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

FORMS = {1: "speakers", 2: "line", 3: "headphones", 4: "microphone", 5: "headset", 6: "handset",
         7: "digital", 8: "spdif", 9: "display"}  # fmt: skip
_NAME = "{A45C254E-DF1C-4EFD-8020-67D146A850E0} 14"
_FORM = "{1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E} 0"


def output_forms() -> dict[str, str]:
    """Full endpoint name -> form of every active playback endpoint; empty when it cannot be read."""
    found: dict[str, str] = {}

    def work() -> None:
        try:
            import comtypes

            try:
                comtypes.CoInitialize()
            except OSError:
                pass  # comtypes initialised this thread on import already
            try:
                _read(found)  # its COM pointers are released when it returns, before the uninitialise
            finally:
                comtypes.CoUninitialize()
        except Exception as exc:  # noqa: BLE001 - an unknown form means "treat it as speakers"
            log.warning("output device types could not be read (%s)", type(exc).__name__)

    # A thread of its own: the caller may be any thread, with or without COM.
    thread = threading.Thread(target=work, name="audio-endpoints", daemon=True)
    thread.start()
    thread.join(5)
    return dict(found)


def _read(found: dict[str, str]) -> None:
    from pycaw.utils import AudioUtilities

    collection = AudioUtilities.GetDeviceEnumerator().EnumAudioEndpoints(0, 1)  # render, active
    for index in range(collection.GetCount()):
        store = collection.Item(index).OpenPropertyStore(0)  # read
        values: dict[str, object] = {}
        for number in range(store.GetCount()):
            key = store.GetAt(number)
            name = str(key).upper()
            if name in (_NAME, _FORM):
                value = store.GetValue(key)
                values[name] = value.GetValue()
        if _NAME in values:
            found[str(values[_NAME])] = FORMS.get(int(values.get(_FORM, 0) or 0), "")  # type: ignore[arg-type]
