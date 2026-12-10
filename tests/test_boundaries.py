# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Boundary check (architecture 3.3, ARC-2, V3).

Runs ``lint-imports`` with the project's rules on the real tree, and on copies of the tree with one
deliberate violation each: every rule must catch its violation, and the listed exceptions must stay
narrow.
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "tamakamo"
HEADER = "# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors\n# SPDX-License-Identifier: GPL-3.0-or-later\n"


def _lint_imports_executable() -> str:
    scripts = Path(sys.executable).parent
    for name in ("lint-imports.exe", "lint-imports"):
        if (scripts / name).exists():
            return str(scripts / name)
    found = shutil.which("lint-imports")
    if found is None:
        pytest.fail("lint-imports is not installed; run `uv sync`")
    return found


def run_lint(src_root: Path) -> subprocess.CompletedProcess[str]:
    """Run the project's import rules against the ``tamakamo`` package found in ``src_root``."""
    env = dict(os.environ, PYTHONPATH=str(src_root), PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [_lint_imports_executable(), "--config", str(ROOT / "pyproject.toml"), "--no-cache"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


@pytest.fixture
def tree_copy(tmp_path: Path) -> Path:
    """A copy of ``src/tamakamo`` under ``tmp_path/src``; returns the package folder."""
    dest = tmp_path / "src" / "tamakamo"
    shutil.copytree(PACKAGE, dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


def add_module(package: Path, relative: str, body: str) -> None:
    path = package / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    for parent in path.relative_to(package).parents:
        init = package / parent / "__init__.py"
        if not init.exists():
            init.write_text(HEADER, encoding="utf-8")
    path.write_text(HEADER + textwrap.dedent(body), encoding="utf-8")


def test_real_tree_keeps_every_rule() -> None:
    result = run_lint(ROOT / "src")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 broken" in result.stdout


def test_clean_copy_keeps_every_rule(tree_copy: Path) -> None:
    result = run_lint(tree_copy.parent)
    assert result.returncode == 0, result.stdout + result.stderr


# Each case: (rule name as printed by import-linter, module to add, its body).
VIOLATIONS = {
    "contracts-import-core": (
        "contracts import nothing else from tamakamo",
        "contracts/_violation.py",
        "from tamakamo.core import bus\n",
    ),
    "core-imports-feature": (
        "core imports only contracts",
        "core/_violation.py",
        "import tamakamo.llm\n",
    ),
    "feature-imports-feature": (
        "feature modules never import each other",
        "commands/_violation.py",
        "from tamakamo.input import SAMPLE_RATE  # commands must know nothing about audio\n",
    ),
    "feature-imports-feature-lazily": (
        "feature modules never import each other",
        "output/_violation.py",
        """
        def later():
            import tamakamo.history

            return tamakamo.history
        """,
    ),
    "feature-imports-ui": (
        "feature modules never import each other",
        "platform/_violation.py",
        "import tamakamo.ui\n",
    ),
    "module-imports-app": (
        "nothing imports app",
        "ui/_violation.py",
        "import tamakamo.app\n",
    ),
    "subprocess-outside-platform": (
        "Windows APIs and processes only in platform",
        "commands/_violation.py",
        "import subprocess\n",
    ),
    "ctypes-outside-platform": (
        "Windows APIs and processes only in platform",
        "output/_violation.py",
        "import ctypes\n",
    ),
    "winreg-in-core": (
        "Windows APIs and processes only in platform",
        "core/_violation.py",
        "import winreg\n",
    ),
    "ctypes-in-other-input-provider": (
        "Windows APIs and processes only in platform",
        "input/providers/vosk.py",
        "import ctypes  # only speex and faster_whisper are listed exceptions\n",
    ),
}


@pytest.mark.parametrize("case", sorted(VIOLATIONS))
def test_deliberate_violation_is_caught(tree_copy: Path, case: str) -> None:
    rule, module, body = VIOLATIONS[case]
    add_module(tree_copy, module, body)
    result = run_lint(tree_copy.parent)
    assert result.returncode != 0, f"{case} was not caught:\n{result.stdout}"
    assert f"{rule} BROKEN" in result.stdout, result.stdout


@pytest.mark.parametrize(
    "module",
    ["input/providers/speex.py", "input/providers/faster_whisper/cublas.py", "platform/winapi.py"],
)
def test_listed_native_loaders_are_allowed(tree_copy: Path, module: str) -> None:
    add_module(tree_copy, module, "import ctypes\n")
    result = run_lint(tree_copy.parent)
    assert result.returncode == 0, result.stdout + result.stderr
