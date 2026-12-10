# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``python -m tamakamo``: the console runner (stage 2; the tray and the main screen come at stage 3)."""

import sys

from tamakamo.app.console import main

sys.exit(main())
