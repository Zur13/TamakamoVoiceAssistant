# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Global hotkeys (contract ``Hotkeys``; FRS-15, CMD-16, RUN-2, section 6.12).

Windows binds a thread hotkey (``RegisterHotKey`` with no window) to the thread that registers it, so
one thread owns all registrations and runs the message loop; ``bind`` hands work to it and waits.
A combination Windows refuses is reported and the previous binding of that action stays; with no
previous binding the action stays without a hotkey until changed. A press becomes
``platform.command {action, by: key}``.
"""

import ctypes
import logging
import queue
import threading
from collections.abc import Callable
from ctypes import wintypes

from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import PlatformCommand

log = logging.getLogger(__name__)

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x8, 0x4000
WM_HOTKEY = 0x0312
WM_APP_WORK = 0x8000 + 1
WM_QUIT = 0x0012
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_MODIFIERS = {"ctrl": MOD_CONTROL, "control": MOD_CONTROL, "alt": MOD_ALT, "shift": MOD_SHIFT, "win": MOD_WIN}
_KEYS = {
    "space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "backspace": 0x08,
    "pause": 0x13, "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}  # fmt: skip
_KEYS.update({f"f{i}": 0x6F + i for i in range(1, 25)})
_KEYS.update({chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)})
_KEYS.update({str(d): 0x30 + d for d in range(10)})

ACTIONS = ("stop", "pause_listening")

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
_user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]


def parse_combination(text: str) -> tuple[int, int] | None:
    """``Ctrl+Alt+Space`` -> (modifiers, virtual key). At least one modifier besides Shift is required,
    so a plain key or Shift+letter can never steal typing. None if invalid."""
    parts = [p.strip().lower() for p in text.split("+") if p.strip()]
    if len(parts) < 2:
        return None
    modifiers = 0
    for part in parts[:-1]:
        if part not in _MODIFIERS:
            return None
        modifiers |= _MODIFIERS[part]
    key = _KEYS.get(parts[-1])
    if key is None or not (modifiers & (MOD_CONTROL | MOD_ALT | MOD_WIN)):
        return None
    return modifiers, key


class WindowsHotkeys:
    """Contract ``Hotkeys``."""

    def __init__(self, bus: EventBus | None = None, on_press: Callable[[str], None] | None = None) -> None:
        self._bus = bus
        self._on_press = on_press
        self._work: queue.Queue[tuple[Callable[[], object], queue.Queue[object]]] = queue.Queue()
        self._ids: dict[str, int] = {}  # action -> hotkey id
        self._combos: dict[str, str] = {}  # action -> combination in use
        self._next_id = 1
        self._ready = threading.Event()
        self._thread_id = 0
        self._thread = threading.Thread(target=self._loop, name="hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(5)

    def bind(self, action: str, combination: str) -> str | None:
        """Register ``combination`` for ``action``; returns ``invalid``, ``taken`` or None on success."""
        return self._call(lambda: self._bind(action, combination))  # type: ignore[return-value]

    def unbind(self, action: str) -> None:
        self._call(lambda: self._unbind(action))

    def binding(self, action: str) -> str | None:
        """The combination in use, or None while the action has no working hotkey."""
        return self._combos.get(action)

    def close(self) -> None:
        if self._thread.is_alive():
            _user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            self._thread.join(5)

    # --- the message thread -------------------------------------------------------------------------

    def _call(self, fn: Callable[[], object]) -> object:
        reply: queue.Queue[object] = queue.Queue()
        self._work.put((fn, reply))
        _user32.PostThreadMessageW(self._thread_id, WM_APP_WORK, 0, 0)
        return reply.get(timeout=5)

    def _bind(self, action: str, combination: str) -> str | None:
        parsed = parse_combination(combination)
        if parsed is None:
            return "invalid"
        modifiers, key = parsed
        new_id = self._next_id
        self._next_id += 1
        if not _user32.RegisterHotKey(None, new_id, modifiers | MOD_NOREPEAT, key):
            error = ctypes.get_last_error()
            log.info("hotkey for %s refused (error %d); the previous binding stays", action, error)
            return "taken" if error == ERROR_HOTKEY_ALREADY_REGISTERED else "refused"
        self._unbind(action)
        self._ids[action] = new_id
        self._combos[action] = combination
        return None

    def _unbind(self, action: str) -> None:
        old = self._ids.pop(action, None)
        self._combos.pop(action, None)
        if old is not None:
            _user32.UnregisterHotKey(None, old)

    def _loop(self) -> None:
        msg = wintypes.MSG()
        _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # create the message queue
        self._thread_id = _kernel32.GetCurrentThreadId()
        self._ready.set()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                action = next((a for a, i in self._ids.items() if i == msg.wParam), None)
                if action is not None:
                    self._pressed(action)
            elif msg.message == WM_APP_WORK:
                while not self._work.empty():
                    fn, reply = self._work.get()
                    try:
                        reply.put(fn())
                    except Exception as exc:  # noqa: BLE001 - reported to the caller
                        reply.put(exc)
        for action in list(self._ids):
            self._unbind(action)

    def _pressed(self, action: str) -> None:
        if self._on_press is not None:
            self._on_press(action)
        if self._bus is not None:
            self._bus.publish(PlatformCommand(action, "key"))  # type: ignore[arg-type]

    # --- tests --------------------------------------------------------------------------------------

    def simulate_press(self, action: str) -> bool:
        """Post the WM_HOTKEY message Windows would send; no real key is pressed."""
        hotkey_id = self._ids.get(action)
        if hotkey_id is None:
            return False
        return bool(_user32.PostThreadMessageW(self._thread_id, WM_HOTKEY, hotkey_id, 0))
