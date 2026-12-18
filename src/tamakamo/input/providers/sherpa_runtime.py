# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which ``onnxruntime.dll`` sherpa-onnx gets.

sherpa-onnx imports the library by name, and Windows ships an old copy of its own in System32. A process
that binds that one dies inside sherpa-onnx ("The requested API version [28] is not available"; seen on
an installed build). ``load`` therefore loads the bundled copy by its full path before sherpa-onnx is
imported: a module already loaded under that name wins over any search. ``require`` turns the remaining
case, another copy loaded even earlier, into an error instead of a crash.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
from ctypes import wintypes
from pathlib import Path

from tamakamo.contracts.errors import ProviderError

log = logging.getLogger(__name__)
NAME = "onnxruntime.dll"


def bundled() -> Path | None:
    spec = importlib.util.find_spec("sherpa_onnx")  # finds the package without importing it
    if spec is None or spec.origin is None:
        return None
    path = Path(spec.origin).parent / "lib" / NAME
    return path if path.is_file() else None


def current() -> Path | None:
    """The file of the module Windows gives for the plain name, if one is loaded."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    handle = kernel32.GetModuleHandleW(NAME)
    if not handle:
        return None
    buffer = ctypes.create_unicode_buffer(32768)
    kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
    return Path(buffer.value)


def load() -> None:
    path = bundled()
    if path is None:
        return
    try:
        ctypes.WinDLL(str(path))
    except OSError as exc:
        log.warning("the bundled ONNX Runtime did not load: %s", exc)


def require() -> None:
    """Call before the first use of sherpa-onnx."""
    path, loaded = bundled(), current()
    if path is not None and loaded is not None and not path.samefile(loaded):
        log.error("another ONNX Runtime was loaded first: %s", loaded)
        raise ProviderError("runtime_conflict", "another onnxruntime.dll is loaded in the process")
