# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``python -m tamakamo``: the app with its tray icon and pages (see ``tamakamo.app.console``)."""

import faulthandler
import sys

from tamakamo.app.console import main
from tamakamo.core.paths import AppPaths


def _record_crashes() -> None:
    """A crash inside a native library leaves the Python stacks of all threads in ``crash.log``: files,
    functions and lines only, never what was said."""
    try:
        folder = AppPaths.from_environment().logs_dir
        folder.mkdir(parents=True, exist_ok=True)
        faulthandler.enable(file=open(folder / "crash.log", "a", encoding="utf-8"), all_threads=True)  # noqa: SIM115
    except OSError:
        pass


_record_crashes()
sys.exit(main())
