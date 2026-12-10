# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""cuBLAS loader (D14, DL-8, section 6.2 step 5).

The ``gpu_runtime`` component holds ``cublas64_12.dll`` and ``cublasLt64_12.dll``. They are loaded by
full path with ``ctypes.WinDLL`` before ``ctranslate2`` is imported; ``PATH`` is not changed. Once a DLL
of that name is loaded, Windows resolves later loads by name to it. ``cublasLt`` goes first because
``cublas`` depends on it.
"""

import ctypes
from pathlib import Path

CUBLAS_DLLS = ("cublasLt64_12.dll", "cublas64_12.dll")

_loaded: list[ctypes.WinDLL] = []


def load_cublas(runtime_dir: Path) -> list[Path]:
    """Load both DLLs from ``runtime_dir``; raises ``FileNotFoundError`` or ``OSError`` on failure.

    Must run in the recognising process before ``import ctranslate2``.
    """
    paths = [runtime_dir / name for name in CUBLAS_DLLS]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} is missing from the GPU runtime folder")
    for path in paths:
        _loaded.append(ctypes.WinDLL(str(path)))
    return paths
