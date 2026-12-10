# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One instance per user session (RUN-5) and opening addresses in the default browser.

A named mutex in the session namespace tells whether the app already runs. A second start then asks
the running instance's tray window to open the main screen and exits: the running process opens its
own address with its session token, which never goes to a file or another process.
"""

import ctypes
import logging
import os
from ctypes import wintypes

from tamakamo.platform.tray import WM_APP_OPEN_MAIN, find_tray_window

log = logging.getLogger(__name__)

MUTEX_NAME = "Local\\Tamakamo.VoiceAssistant"
ERROR_ALREADY_EXISTS = 183
ASFW_ANY = 0xFFFFFFFF
OPENABLE = ("http://127.0.0.1:", "http://localhost:", "ms-settings:")

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
_kernel32.CreateMutexW.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]


class SingleInstance:
    """``first`` is False when another instance of this user's session holds the mutex."""

    def __init__(self, name: str = MUTEX_NAME) -> None:
        self._handle = _kernel32.CreateMutexW(None, False, name)
        error = ctypes.get_last_error()
        if not self._handle:
            raise OSError(error, "CreateMutexW failed")
        self.first = error != ERROR_ALREADY_EXISTS

    def close(self) -> None:
        if self._handle:
            _kernel32.CloseHandle(self._handle)
            self._handle = None


def ask_running_instance_to_open_main() -> bool:
    """False if the running instance's tray window was not found (it may still be starting)."""
    hwnd = find_tray_window()
    if hwnd is None:
        return False
    _user32.AllowSetForegroundWindow(ASFW_ANY)  # so its browser window may come to the front
    return bool(_user32.PostMessageW(hwnd, WM_APP_OPEN_MAIN, 0, 0))


def open_uri(uri: str) -> bool:
    """Open the app's own local address or a Windows settings page with the default handler."""
    if not uri.startswith(OPENABLE):
        log.warning("refused to open an address outside the app")
        return False
    try:
        os.startfile(uri)  # type: ignore[attr-defined]  # Windows only
        return True
    except OSError as exc:
        log.warning("could not open an address (%s)", type(exc).__name__)
        return False
