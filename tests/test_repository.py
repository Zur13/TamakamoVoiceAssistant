# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Repository rules: licence, SPDX headers (REL-1) and the ignore list (REL-8)."""

import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPDX = "# SPDX-License-Identifier: GPL-3.0-or-later"


def python_sources() -> list[Path]:
    return sorted(p for folder in ("src", "tests") for p in (ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts)


def test_licence_is_gpl3_or_later() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU GENERAL PUBLIC LICENSE" in text and "Version 3, 29 June 2007" in text
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["license"] == "GPL-3.0-or-later"
    assert meta["requires-python"].startswith(">=3.12,<3.13")


@pytest.mark.parametrize("path", python_sources(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_source_carries_the_spdx_header(path: Path) -> None:
    head = path.read_text(encoding="utf-8").splitlines()[:3]
    assert SPDX in head, f"{path.relative_to(ROOT)} lacks the SPDX header"


@pytest.mark.parametrize(
    "path",
    [
        "models/vosk-small-ru/am/final.mdl",
        "x/voice.onnx",
        "wake_samples/s1.wav",
        "history/history.jsonl",
        "logs/app.log",
        "third_party/speexdsp/build/libspeexdsp.dll",
        "echo.json",
        "src/tamakamo/__pycache__/x.cpython-312.pyc",
    ],
)
def test_gitignore_never_admits_data(path: str) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
    assert result.returncode == 0, f"{path} is not ignored"


def test_gitignore_never_hides_sources() -> None:
    """Data patterns must not swallow code, for example ``history/`` hiding ``tamakamo.history``."""
    files = [p.relative_to(ROOT).as_posix() for p in python_sources()]
    files += ["pyproject.toml", "uv.lock", "LICENSE", "README.md", "docs/contracts/contracts.md"]
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"],
        cwd=ROOT,
        input="\n".join(files),
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "", f"ignored sources:\n{result.stdout}"
