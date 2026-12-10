# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tray icon (contract ``Tray``; RUN-1, RUN-5, RUN-12, FRS-14, section 6.12).

A hidden top-level window on its own thread owns the notification icon. A left click opens the main
screen; the right-click menu holds Main screen, Settings, Pause or Resume listening, Stop and Exit, each
labelled in the interface language at the moment it opens (LNG-10). The icon colour and tooltip follow
``app.state``. Commands become ``platform.command {action, by: tray}``. The window class is also how a
second start finds the running instance (``SingleInstance``): it posts ``WM_APP_OPEN_MAIN``, so the
session token never leaves the running process.
"""

import ctypes
import logging
import math
import threading
from collections.abc import Callable
from ctypes import wintypes

from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import AppPhase, PlatformAction, PlatformCommand

log = logging.getLogger(__name__)

WINDOW_CLASS = "Tamakamo.TrayWindow"
WM_APP = 0x8000
WM_TRAY_CALLBACK = WM_APP + 1
WM_APP_STATE = WM_APP + 2
WM_APP_OPEN_MAIN = WM_APP + 4
WM_CLOSE, WM_DESTROY, WM_NULL, WM_COMMAND = 0x0010, 0x0002, 0x0000, 0x0111
WM_LBUTTONUP, WM_RBUTTONUP, WM_CONTEXTMENU = 0x0202, 0x0205, 0x007B
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
NIF_MESSAGE, NIF_ICON, NIF_TIP = 0x1, 0x2, 0x4
MF_STRING, MF_SEPARATOR = 0x0, 0x800
TPM_RIGHTBUTTON, TPM_RETURNCMD, TPM_NONOTIFY = 0x2, 0x100, 0x80
MB_YESNO, MB_ICONQUESTION, MB_SETFOREGROUND, MB_TOPMOST, IDYES = 0x4, 0x20, 0x10000, 0x40000, 6
SM_CXSMICON = 49

STATE_COLOURS: dict[str, tuple[int, int, int]] = {
    "idle": (46, 139, 87),
    "command_window": (30, 136, 229),
    "recording": (30, 136, 229),
    "processing": (249, 168, 37),
    "speaking": (142, 36, 170),
    "paused": (150, 150, 150),
    "not_configured": (150, 150, 150),
    "error": (229, 57, 53),
    "mic_busy": (229, 57, 53),
    "no_signal": (229, 57, 53),
}
MENU: tuple[tuple[int, str | None, PlatformAction | None], ...] = (
    (1, "tray.main", "open_main"),
    (2, "tray.settings", "open_settings"),
    (0, None, None),
    (3, "tray.pause_listening", "pause_listening"),
    (4, "tray.stop", "stop"),
    (0, None, None),
    (5, "tray.exit", "exit"),
)

LRESULT = wintypes.LPARAM
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR)]  # fmt: skip


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT), ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON), ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD), ("szInfo", wintypes.WCHAR * 256),
                ("uVersion", wintypes.UINT), ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
                ("guidItem", GUID), ("hBalloonIcon", wintypes.HICON)]  # fmt: skip


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]  # fmt: skip


class ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wintypes.BOOL), ("xHotspot", wintypes.DWORD), ("yHotspot", wintypes.DWORD),
                ("hbmMask", wintypes.HBITMAP), ("hbmColor", wintypes.HBITMAP)]  # fmt: skip


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_shell32 = ctypes.WinDLL("shell32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.DefWindowProcW.restype = LRESULT
_user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
_user32.RegisterClassW.restype = wintypes.ATOM
_user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
_user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                    wintypes.HINSTANCE, wintypes.LPVOID]  # fmt: skip
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.DestroyWindow.argtypes = [wintypes.HWND]
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.DispatchMessageW.restype = LRESULT
_user32.PostQuitMessage.argtypes = [ctypes.c_int]
_user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
_user32.RegisterWindowMessageW.restype = wintypes.UINT
_user32.CreatePopupMenu.restype = wintypes.HMENU
_user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
_user32.DestroyMenu.argtypes = [wintypes.HMENU]
_user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wintypes.HWND, wintypes.LPVOID]  # fmt: skip
_user32.TrackPopupMenu.restype = ctypes.c_int
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
_user32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
_user32.CreateIconIndirect.restype = wintypes.HICON
_user32.DestroyIcon.argtypes = [wintypes.HICON]
_user32.GetSystemMetrics.argtypes = [ctypes.c_int]
_user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
_user32.FindWindowW.restype = wintypes.HWND
_shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
_shell32.Shell_NotifyIconW.restype = wintypes.BOOL
_gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.POINTER(BITMAPINFOHEADER), wintypes.UINT,
                                    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]  # fmt: skip
_gdi32.CreateDIBSection.restype = wintypes.HBITMAP
_gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT, wintypes.LPVOID]
_gdi32.CreateBitmap.restype = wintypes.HBITMAP
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def icon_pixels(size: int, colour: tuple[int, int, int], hollow: bool = False) -> bytes:
    """BGRA rows, top-down: an anti-aliased disc in ``colour`` with a white centre dot; ``hollow``
    draws a ring (not configured)."""
    out = bytearray(size * size * 4)
    centre = (size - 1) / 2
    outer = size / 2 - 0.5
    ring = max(1.5, size / 8)
    dot = size / 6
    r, g, b = colour
    for y in range(size):
        for x in range(size):
            d = math.hypot(x - centre, y - centre)
            a = min(1.0, max(0.0, outer - d + 0.5))
            if hollow:
                a *= min(1.0, max(0.0, d - (outer - ring) + 0.5))
            white = 0.0 if hollow else min(1.0, max(0.0, dot - d + 0.5))
            i = (y * size + x) * 4
            out[i] = round(b + (255 - b) * white)
            out[i + 1] = round(g + (255 - g) * white)
            out[i + 2] = round(r + (255 - r) * white)
            out[i + 3] = round(255 * a)
    return bytes(out)


def _make_icon(size: int, pixels: bytes) -> int:
    header = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), size, -size, 1, 32, 0, 0, 0, 0, 0, 0)
    bits = ctypes.c_void_p()
    colour = _gdi32.CreateDIBSection(None, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
    if not colour or not bits.value:
        raise OSError(ctypes.get_last_error(), "CreateDIBSection failed")
    ctypes.memmove(bits.value, pixels, len(pixels))
    mask_bits = ctypes.create_string_buffer(((size + 15) // 16) * 2 * size)
    mask = _gdi32.CreateBitmap(size, size, 1, 1, mask_bits)
    try:
        info = ICONINFO(True, 0, 0, mask, colour)
        icon = _user32.CreateIconIndirect(ctypes.byref(info))
        if not icon:
            raise OSError(ctypes.get_last_error(), "CreateIconIndirect failed")
        return int(icon)
    finally:
        _gdi32.DeleteObject(mask)
        _gdi32.DeleteObject(colour)


class WindowsTray:
    """Contract ``Tray``. ``label(key)``: an interface string; ``paused()``: the listening pause."""

    def __init__(self, bus: EventBus, label: Callable[[str], str], paused: Callable[[], bool]) -> None:
        self._bus = bus
        self._label = label
        self._paused = paused
        self._state: str = "not_configured"
        self._icons: dict[str, int] = {}
        self._hwnd: int | None = None
        self._ready = threading.Event()
        self._added = False
        self._wndproc = WNDPROC(self._window_proc)  # kept alive with the object
        self._taskbar_created = 0
        self._thread = threading.Thread(target=self._loop, name="tray", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)

    # --- contract ------------------------------------------------------------------------------

    def show_state(self, state: AppPhase) -> None:
        self._state = state
        if self._hwnd:
            _user32.PostMessageW(self._hwnd, WM_APP_STATE, 0, 0)

    def confirm(self, text: str) -> bool:
        """Native Yes/No confirmation, on top, from any thread."""
        flags = MB_YESNO | MB_ICONQUESTION | MB_SETFOREGROUND | MB_TOPMOST
        return int(_user32.MessageBoxW(None, text, self._label("app.name"), flags)) == IDYES

    def refresh(self) -> None:
        """Relabel the tooltip after an interface language change (the menu is labelled when opened)."""
        self.show_state(self._state)  # type: ignore[arg-type]

    def close(self) -> None:
        if self._hwnd:
            _user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
        self._thread.join(timeout=5.0)

    # --- the tray thread -----------------------------------------------------------------------

    def _loop(self) -> None:
        instance = _kernel32.GetModuleHandleW(None)
        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = instance
        wc.lpszClassName = WINDOW_CLASS
        registered = _user32.RegisterClassW(ctypes.byref(wc))
        try:
            hwnd = _user32.CreateWindowExW(0, WINDOW_CLASS, "Tamakamo", 0, 0, 0, 0, 0, None, None, instance, None)
            if not hwnd:
                log.warning("tray: window not created (%d)", ctypes.get_last_error())
                return
            self._hwnd = hwnd
            self._taskbar_created = int(_user32.RegisterWindowMessageW("TaskbarCreated"))
            self._add_icon()
            self._ready.set()
            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self._ready.set()
            self._hwnd = None
            for icon in self._icons.values():
                _user32.DestroyIcon(icon)
            self._icons.clear()
            if registered:
                _user32.UnregisterClassW(WINDOW_CLASS, instance)

    def _window_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        try:
            if msg == WM_TRAY_CALLBACK:
                event = lparam & 0xFFFF
                if event == WM_LBUTTONUP:
                    self._command("open_main")
                elif event in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    self._menu(hwnd)
                return 0
            if msg == WM_APP_STATE:
                self._notify(NIM_MODIFY)
                return 0
            if msg == WM_APP_OPEN_MAIN:
                self._command("open_main")
                return 0
            if self._taskbar_created and msg == self._taskbar_created:
                self._added = False
                self._add_icon()  # Explorer restarted
                return 0
            if msg == WM_CLOSE:
                _user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                if self._added:
                    self._notify(NIM_DELETE)
                _user32.PostQuitMessage(0)
                return 0
        except Exception:  # noqa: BLE001 - an exception must never cross into Windows
            log.exception("tray: message failed")
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _add_icon(self) -> None:
        self._added = self._notify(NIM_ADD)
        if not self._added:
            log.info("tray: icon not added yet (Explorer not ready); waiting for TaskbarCreated")

    def _notify(self, operation: int) -> bool:
        data = NOTIFYICONDATAW()
        data.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        data.hWnd = self._hwnd
        data.uID = 1
        if operation != NIM_DELETE:
            data.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
            data.uCallbackMessage = WM_TRAY_CALLBACK
            data.hIcon = self._icon(self._state)
            data.szTip = f"{self._label('app.name')}: {self._label('state.' + self._state)}"[:127]
        return bool(_shell32.Shell_NotifyIconW(operation, ctypes.byref(data)))

    def _icon(self, state: str) -> int:
        if state not in self._icons:
            size = int(_user32.GetSystemMetrics(SM_CXSMICON)) or 16
            colour = STATE_COLOURS.get(state, STATE_COLOURS["error"])
            self._icons[state] = _make_icon(size, icon_pixels(size, colour, hollow=state == "not_configured"))
        return self._icons[state]

    def _menu(self, hwnd: int) -> None:
        menu = _user32.CreatePopupMenu()
        try:
            for item_id, key, _ in MENU:
                if key is None:
                    _user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
                    continue
                if key == "tray.pause_listening" and self._paused():
                    key = "tray.resume_listening"
                _user32.AppendMenuW(menu, MF_STRING, item_id, self._label(key))
            point = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(point))
            _user32.SetForegroundWindow(hwnd)  # or the menu does not close on a click elsewhere
            chosen = _user32.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                                            point.x, point.y, 0, hwnd, None)  # fmt: skip
            _user32.PostMessageW(hwnd, WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(menu)
        action = next((a for item_id, _, a in MENU if item_id == chosen and item_id), None)
        if action is not None:
            self._command(action)

    def _command(self, action: PlatformAction) -> None:
        self._bus.publish(PlatformCommand(action, "tray"))


def find_tray_window() -> int | None:
    """The running instance's tray window, if any."""
    hwnd = _user32.FindWindowW(WINDOW_CLASS, None)
    return int(hwnd) if hwnd else None
