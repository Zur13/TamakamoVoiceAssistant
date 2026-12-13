# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the per-user installer (INS-1 ... INS-3, REL-3).

    powershell -NoProfile -File tools\\build_speexdsp.ps1
    uv run python installer/build.py              # stage build\\installer\\app and check it runs
    uv run python installer/build.py --compile    # and build TamakamoSetup-<version>.exe with Inno Setup 6

The stage holds a relocatable CPython (uv's python-build-standalone), the locked runtime dependencies,
the app's wheel, its data folders and the speexdsp DLL; no models and no GPU libraries (INS-2). The
installer needs no network (INS-8).
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "installer"
STAGE = BUILD / "app"
OUT = BUILD / "out"
PYTHON = "3.12"
DLL = ROOT / "build" / "speexdsp" / "libspeexdsp.dll"
DATA_FOLDERS = ("locales", "builtin", "responses")
SKIPPED_PYTHON = ("__pycache__", "test", "tests", "idlelib", "tkinter", "tcl", "turtledemo", "ensurepip")
GPU_LIBRARIES = ("cudnn*.dll", "cublas*.dll", "cufft*.dll", "cudart*.dll", "nvrtc*.dll")
"""Never shipped (INS-2, REL-6): CTranslate2's wheel brings a cuDNN stub; a GPU runtime is downloaded."""


def run(*args: str, **kwargs: object) -> str:
    print("> " + " ".join(args), flush=True)
    done = subprocess.run(args, check=True, capture_output=True, text=True, encoding="utf-8", **kwargs)  # type: ignore[call-overload]
    return done.stdout.strip()


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def stage() -> None:
    if not DLL.is_file():
        sys.exit("build the echo canceller first: powershell -NoProfile -File tools\\build_speexdsp.ps1")
    shutil.rmtree(BUILD, ignore_errors=True)
    run("uv", "python", "install", PYTHON)
    # --no-project --system: in the project, "find" would answer with the project's virtual environment
    interpreter = Path(run("uv", "python", "find", "--no-project", "--system", "--managed-python", PYTHON))
    shutil.copytree(interpreter.parent, STAGE / "python", ignore=shutil.ignore_patterns(*SKIPPED_PYTHON, "*.pyc"))
    (STAGE / "python" / "Lib" / "EXTERNALLY-MANAGED").unlink(missing_ok=True)
    python = str(STAGE / "python" / "python.exe")
    requirements = BUILD / "requirements.txt"
    run("uv", "export", "--locked", "--no-dev", "--no-emit-project", "--quiet", "-o", str(requirements), cwd=ROOT)
    run("uv", "pip", "install", "--python", python, "-r", str(requirements))
    run("uv", "build", "--wheel", "-o", str(BUILD / "dist"), cwd=ROOT)
    wheel = next((BUILD / "dist").glob("tamakamo-*.whl"))
    run("uv", "pip", "install", "--python", python, "--no-deps", str(wheel))
    for pattern in GPU_LIBRARIES:
        for library in (STAGE / "python" / "Lib" / "site-packages").rglob(pattern):
            print(f"not shipped: {library.relative_to(STAGE)}")
            library.unlink()
    for name in DATA_FOLDERS:
        shutil.copytree(ROOT / name, STAGE / name)
    (STAGE / "catalog").mkdir()
    shutil.copy2(ROOT / "catalog" / "catalog.json", STAGE / "catalog" / "catalog.json")
    (STAGE / "lib").mkdir()
    shutil.copy2(DLL, STAGE / "lib" / "libspeexdsp.dll")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / name, STAGE / name)


def check() -> None:
    """The staged app runs by itself: it finds its own data folders and imports every module."""
    python = str(STAGE / "python" / "python.exe")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PYTHON", "TAMAKAMO", "VIRTUAL_ENV"))}
    found = run(python, "-c", "from tamakamo.core.paths import find_program_dir; print(find_program_dir())",
                cwd=BUILD, env=env)  # fmt: skip
    if Path(found).resolve() != STAGE.resolve():
        sys.exit(f"the staged app finds its program folder at {found}, not {STAGE}")
    run(python, "-c", "import tamakamo.app.wiring, tamakamo.app.console, tamakamo.app.uninstall; "
        "import faster_whisper, vosk, piper, sherpa_onnx, sounddevice; print('imports ok')", cwd=BUILD, env=env)  # fmt: skip
    run(python, "-m", "tamakamo", "--help", cwd=BUILD, env=env)
    size = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file())
    print(f"staged {size / 1e6:.0f} MB in {STAGE}")


def iscc() -> str:
    found = shutil.which("iscc") or shutil.which("ISCC")
    if found:
        return found
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):  # fmt: skip
        candidate = Path(base or "") / "Inno Setup 6" / "ISCC.exe"
        if candidate.is_file():
            return str(candidate)
    sys.exit("Inno Setup 6 (ISCC.exe) is needed to build the installer: https://jrsoftware.org/isinfo.php")


def compile_installer() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    run(iscc(), "/Qp", f"/DAppVersion={version()}", f"/DStage={STAGE}", f"/O{OUT}", str(ROOT / "installer" / "tamakamo.iss"))
    setup = OUT / f"TamakamoSetup-{version()}.exe"
    digest = hashlib.sha256(setup.read_bytes()).hexdigest()
    (OUT / f"{setup.name}.sha256").write_text(f"{digest}  {setup.name}\n", encoding="ascii")
    print(f"{setup} ({setup.stat().st_size / 1e6:.0f} MB), SHA-256 {digest}")
    return setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compile", action="store_true", help="build the installer with Inno Setup")
    args = parser.parse_args()
    stage()
    check()
    if args.compile:
        compile_installer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
