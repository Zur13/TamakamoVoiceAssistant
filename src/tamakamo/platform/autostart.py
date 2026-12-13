# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Autostart (contract ``Autostart``; INS-9, D25, section 6.12, AC-17).

The app's value in the user's ``Run`` key starts it at sign-in. Windows records a switch in Task Manager
or Settings > Apps > Startup in ``StartupApproved\\Run``: a binary value whose first byte is even when
enabled (2) and odd when disabled (3), followed by the time of the change. ``state`` reads both each
time; the app never re-enables autostart silently. ``set(True)`` is the user's own switch on the
General page: it writes the value and clears a "disabled" mark Windows keeps for it.
"""

import logging
import winreg
from collections.abc import Callable

from tamakamo.contracts.platform import AutostartState

log = logging.getLogger(__name__)

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
APPROVED_KEY = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"
VALUE_NAME = "Tamakamo"
ENABLED_MARK = bytes([2]) + bytes(11)


class WindowsAutostart:
    def __init__(
        self,
        command: Callable[[], str],
        *,
        value_name: str = VALUE_NAME,
        run_key: str = RUN_KEY,
        approved_key: str = APPROVED_KEY,
        root: int = winreg.HKEY_CURRENT_USER,
    ) -> None:
        """``command``: the full command line that starts the app (quoted executable and arguments)."""
        self._command = command
        self._name = value_name
        self._run_key = run_key
        self._approved_key = approved_key
        self._root = root

    def state(self) -> AutostartState:
        if self._read(self._run_key) is None:
            return AutostartState(False, "no_entry")
        mark = self._read(self._approved_key)
        if isinstance(mark, bytes) and mark and mark[0] & 1:
            return AutostartState(False, "disabled_by_user")
        return AutostartState(True)

    def set(self, enabled: bool) -> None:
        if enabled:
            with winreg.CreateKeyEx(self._root, self._run_key, 0, winreg.KEY_SET_VALUE) as key:
                winreg.SetValueEx(key, self._name, 0, winreg.REG_SZ, self._command())
            mark = self._read(self._approved_key)
            if isinstance(mark, bytes) and mark and mark[0] & 1:
                with winreg.CreateKeyEx(self._root, self._approved_key, 0, winreg.KEY_SET_VALUE) as key:
                    winreg.SetValueEx(key, self._name, 0, winreg.REG_BINARY, ENABLED_MARK)
            log.info("autostart switched on")
        else:
            try:
                with winreg.OpenKey(self._root, self._run_key, 0, winreg.KEY_SET_VALUE) as key:
                    winreg.DeleteValue(key, self._name)
            except FileNotFoundError:
                pass
            log.info("autostart switched off")

    def remove(self) -> None:
        """Uninstall: the ``Run`` entry and Windows' record of it (INS-6)."""
        for path in (self._run_key, self._approved_key):
            try:
                with winreg.OpenKey(self._root, path, 0, winreg.KEY_SET_VALUE) as key:
                    winreg.DeleteValue(key, self._name)
            except FileNotFoundError:
                pass

    def _read(self, path: str) -> object | None:
        try:
            with winreg.OpenKey(self._root, path, 0, winreg.KEY_QUERY_VALUE) as key:
                value, _ = winreg.QueryValueEx(key, self._name)
                return value
        except FileNotFoundError:
            return None
        except OSError as exc:
            log.info("autostart state unreadable (%s)", type(exc).__name__)
            return None
