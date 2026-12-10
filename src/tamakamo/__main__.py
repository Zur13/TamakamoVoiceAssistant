# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``python -m tamakamo``: the app with its tray icon and pages (see ``tamakamo.app.console``)."""

import sys

from tamakamo.app.console import main

sys.exit(main())
