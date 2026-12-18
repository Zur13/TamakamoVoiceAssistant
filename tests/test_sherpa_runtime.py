# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""sherpa-onnx must get its own onnxruntime.dll, never the old copy in System32. Each case runs in its
own process: a DLL stays loaded once it is."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SYSTEM_COPY = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "onnxruntime.dll"


def run(code: str) -> str:
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-800:]
    return result.stdout


def test_the_bundled_copy_is_used_also_when_the_system_one_is_loaded_later() -> None:
    out = run(f"""
import ctypes, pathlib
from tamakamo.input.providers import sherpa_runtime as runtime  # the package loads the bundled copy
system = pathlib.Path({str(SYSTEM_COPY)!r})
if system.is_file():
    ctypes.WinDLL(str(system))
import sherpa_onnx
runtime.require()
print(runtime.current().samefile(runtime.bundled()))
""")
    assert out.strip() == "True"


@pytest.mark.skipif(not SYSTEM_COPY.is_file(), reason="no onnxruntime.dll in System32")
def test_another_copy_loaded_first_is_an_error_and_not_a_crash() -> None:
    out = run(f"""
import ctypes, pathlib
ctypes.WinDLL({str(SYSTEM_COPY)!r})
from tamakamo.contracts.errors import ProviderError
from tamakamo.input.providers import sherpa_kws, silero
for build in (lambda: silero.SileroVad(pathlib.Path("none.onnx")),
              lambda: sherpa_kws.Spotter("en", pathlib.Path("none"), pathlib.Path("none.txt"), None)):
    try:
        build()
    except ProviderError as error:
        print(error.code)
""")
    assert out.split() == ["runtime_conflict", "runtime_conflict"]
