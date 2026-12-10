# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Other apps' sound during a request (contract ``OtherAudio``; RUN-13, D30, section 6.14, V17).

- **Duck:** the audio sessions of the Windows default output device, and of the app's own output device
  when it is another one (Core Audio session managers, as in the Windows volume mixer), except the app's
  own process, are set to ``volume × duck_level``. Their original volumes go to ``ducking.json`` before
  the first change. Sessions created meanwhile are lowered too.
- **Pause:** media sessions playing in the Windows media transport controls get an explicit pause
  (never a toggle) and are recorded; all audio sessions are ducked as well. At the end exactly those
  still paused get an explicit play.
- **Restore:** saved volumes come back, except where the user changed the volume meanwhile (the current
  volume differs from the one set here), then ``ducking.json`` is deleted.
- **Recover:** at start, volumes left in ``ducking.json`` by a crash are restored, matching sessions by
  instance identifier, else by executable path. Media is not resumed.
- An error never stops a request: it is logged with a code and kept for the Audio page.

Libraries (V17): pycaw and comtypes (MIT) for Core Audio, pywinrt (MIT) for the media controls. All COM
work runs on one worker thread that initialises COM for itself.
"""

import asyncio
import logging
import os
import queue
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from tamakamo.core.files import atomic_write_json, read_json

log = logging.getLogger(__name__)

POLL_S = 0.5
SAME = 0.01  # volume difference below which a session still has the value set here


@dataclass
class Saved:
    key: str  # session instance identifier
    exe: str
    device: str
    original: float
    lowered: float


class Session(Protocol):
    key: str
    exe: str
    pid: int
    device: str

    def volume(self) -> float: ...

    def set_volume(self, value: float) -> None: ...


class SessionBackend(Protocol):
    def sessions(self, devices: set[str | None]) -> list[Session]:
        """Sessions of the named endpoints; None is the Windows default output device."""
        ...


class MediaBackend(Protocol):
    def pause_playing(self) -> list[str]:
        """Pause every playing media session; returns their ids."""
        ...

    def play_paused(self, ids: list[str]) -> None:
        """Play those of ``ids`` still paused."""
        ...


# --- Core Audio through pycaw ---------------------------------------------------------------------


class _CoreSession:
    def __init__(self, control: Any, device: str) -> None:
        self._control = control
        self.device = device
        self.pid = int(control.ProcessId or 0)
        self.key = str(control.InstanceIdentifier or "")
        self.exe = _exe(self.pid)

    def volume(self) -> float:
        return float(self._control.SimpleAudioVolume.GetMasterVolume())

    def set_volume(self, value: float) -> None:
        self._control.SimpleAudioVolume.SetMasterVolume(max(0.0, min(1.0, value)), None)


def _exe(pid: int) -> str:
    if pid <= 0:
        return ""
    try:
        import psutil

        return str(psutil.Process(pid).exe())
    except Exception:  # noqa: BLE001 - a process gone or protected: matched by instance id only
        return ""


class CoreAudioSessions:
    """``SessionBackend`` over pycaw; call only on a thread that initialised COM."""

    def sessions(self, devices: set[str | None]) -> list[Session]:
        from comtypes import COMError
        from pycaw.pycaw import IAudioSessionControl2
        from pycaw.utils import AudioSession

        out: list[Session] = []
        for device in self._devices(devices):
            try:
                manager = device.AudioSessionManager
                enumerator = manager.GetSessionEnumerator()
                for i in range(enumerator.GetCount()):
                    control = enumerator.GetSession(i)
                    if control is None:
                        continue
                    session = AudioSession(control.QueryInterface(IAudioSessionControl2))
                    out.append(_CoreSession(session, device.FriendlyName or ""))
            except (COMError, OSError, ValueError) as exc:
                log.info("sessions of an output device unreadable (%s)", type(exc).__name__)
        return out

    @staticmethod
    def _devices(names: set[str | None]) -> list[Any]:
        from pycaw.pycaw import AudioUtilities
        from pycaw.utils import EDataFlow

        found = []
        if None in names:
            speakers = AudioUtilities.GetSpeakers()
            if speakers is not None:
                found.append(speakers)
        wanted = {n for n in names if n}
        if wanted:
            for device in AudioUtilities.GetAllDevices(EDataFlow.eRender.value, 1):  # active render endpoints
                if device.FriendlyName in wanted and all(d.id != device.id for d in found):
                    found.append(device)
        return found


class MediaControls:
    """``MediaBackend`` over the Windows media transport controls (pywinrt)."""

    def pause_playing(self) -> list[str]:
        return asyncio.run(self._pause())

    def play_paused(self, ids: list[str]) -> None:
        asyncio.run(self._play(ids))

    @staticmethod
    async def _manager() -> Any:
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager as Manager

        return await Manager.request_async()

    async def _pause(self) -> list[str]:
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status

        paused = []
        for session in (await self._manager()).get_sessions():
            info = session.get_playback_info()
            if info is not None and info.playback_status == Status.PLAYING:
                if await session.try_pause_async():
                    paused.append(session.source_app_user_model_id)
        return paused

    async def _play(self, ids: list[str]) -> None:
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status

        for session in (await self._manager()).get_sessions():
            info = session.get_playback_info()
            if session.source_app_user_model_id in ids and info is not None and info.playback_status == Status.PAUSED:
                await session.try_play_async()


# --- the controller -------------------------------------------------------------------------------


class SystemOtherAudio:
    """Contract ``OtherAudio``. Thread-safe: every call runs on the controller's own COM thread."""

    def __init__(
        self,
        state_file: Path,
        sessions: SessionBackend | None = None,
        media: MediaBackend | None = None,
        *,
        include: Callable[[Session], bool] | None = None,
        com: bool = True,
    ) -> None:
        self._file = state_file
        self._sessions = sessions or CoreAudioSessions()
        self._media = media or MediaControls()
        own = os.getpid()
        self._include = include or (lambda s: s.pid != own)
        self._saved: dict[str, Saved] = {}
        self._paused_media: list[str] = []
        self._devices: set[str | None] = set()
        self._duck_level = 1.0
        self._active = False
        self._error: str | None = None
        self._work: queue.Queue[tuple[Callable[[], Any], queue.Queue[Any]] | None] = queue.Queue()
        self._com = com
        self._thread = threading.Thread(target=self._loop, name="other-audio", daemon=True)
        self._thread.start()

    # --- contract -----------------------------------------------------------------------------------

    def lower(self, mode: str, duck_level: float, app_device: str | None) -> None:
        self._call(lambda: self._lower(mode, duck_level, app_device))

    def restore(self) -> None:
        self._call(self._restore)

    def recover(self) -> None:
        self._call(self._recover)

    def last_error(self) -> str | None:
        return self._error

    @property
    def active(self) -> bool:
        return self._active

    def close(self) -> None:
        if self._active:
            self.restore()
        self._work.put(None)
        self._thread.join(5)

    # --- the worker ---------------------------------------------------------------------------------

    def _call(self, fn: Callable[[], Any]) -> None:
        reply: queue.Queue[Any] = queue.Queue()
        self._work.put((fn, reply))
        reply.get(timeout=30)

    def _loop(self) -> None:
        if self._com:
            import comtypes

            try:
                comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            except OSError:
                pass  # comtypes initialised this thread on import already; either mode serves these calls
        while True:
            try:
                item = self._work.get(timeout=POLL_S)
            except queue.Empty:
                if self._active:
                    self._guard(self._lower_new)
                continue
            if item is None:
                return
            fn, reply = item
            self._guard(fn)
            reply.put(None)

    def _guard(self, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - never stops a request (NFR-5)
            self._error = type(exc).__name__
            log.warning("other apps' sound: %s", self._error)

    # --- operations ---------------------------------------------------------------------------------

    def _lower(self, mode: str, duck_level: float, app_device: str | None) -> None:
        devices: set[str | None] = {None} | ({app_device} if app_device else set())
        if self._active:
            leaving = self._devices - devices
            self._devices = devices
            if leaving:
                self._restore_where(lambda s: s.device in {d for d in leaving if d})
            self._lower_new()
            return
        self._error = None
        self._active = True
        self._devices = devices
        self._duck_level = max(0.0, min(1.0, duck_level))
        if mode == "pause":
            try:
                self._paused_media = self._media.pause_playing()
            except Exception as exc:  # noqa: BLE001 - ducking still applies
                self._error = f"pause:{type(exc).__name__}"
                self._paused_media = []
        self._lower_new()
        log.info("other apps lowered: %d sessions, %d media paused", len(self._saved), len(self._paused_media))

    def _lower_new(self) -> None:
        """Lower every session not lowered yet; ``ducking.json`` is written before any change."""
        fresh = [s for s in self._sessions.sessions(self._devices) if self._include(s) and s.key and s.key not in self._saved]
        if not fresh:
            return
        changes = []
        for session in fresh:
            original = session.volume()
            saved = Saved(session.key, session.exe, session.device, original, original * self._duck_level)
            self._saved[session.key] = saved
            changes.append((session, saved))
        self._write()
        for session, saved in changes:
            session.set_volume(saved.lowered)

    def _restore(self) -> None:
        if not self._active:
            return
        self._restore_where(lambda saved: True)
        if self._paused_media:
            try:
                self._media.play_paused(self._paused_media)
            except Exception as exc:  # noqa: BLE001
                self._error = f"play:{type(exc).__name__}"
        log.info("other apps restored")
        self._paused_media = []
        self._active = False
        self._saved.clear()
        self._file.unlink(missing_ok=True)

    def _restore_where(self, which: Callable[[Saved], bool]) -> None:
        devices = self._devices | {saved.device for saved in self._saved.values() if saved.device}
        current = {s.key: s for s in self._sessions.sessions(devices)}
        kept = 0
        for key, saved in list(self._saved.items()):
            if not which(saved):
                continue
            session = current.get(key)
            if session is not None:
                if abs(session.volume() - saved.lowered) <= SAME:
                    session.set_volume(saved.original)
                else:
                    kept += 1  # the user changed it meanwhile: their value stays
            del self._saved[key]
        if kept:
            log.info("%d session volumes changed by the user were kept", kept)
        self._write()

    def _recover(self) -> None:
        data = read_json(self._file, default=None)
        if not isinstance(data, dict):
            return
        entries = [Saved(**e) for e in data.get("sessions", []) if isinstance(e, dict)]
        devices: set[str | None] = {None} | {e.device for e in entries if e.device}
        sessions = self._sessions.sessions(devices)
        by_key = {s.key: s for s in sessions}
        by_exe = {s.exe: s for s in sessions if s.exe}
        restored = 0
        for entry in entries:
            session = by_key.get(entry.key) or (by_exe.get(entry.exe) if entry.exe else None)
            if session is not None and abs(session.volume() - entry.lowered) <= SAME:
                session.set_volume(entry.original)
                restored += 1
        log.info("recovered %d session volumes after an unclean end", restored)
        self._file.unlink(missing_ok=True)

    def _write(self) -> None:
        if self._saved or self._paused_media:
            atomic_write_json(self._file, {"version": 1, "sessions": [asdict(s) for s in self._saved.values()],
                                           "media": list(self._paused_media)})  # fmt: skip
        else:
            self._file.unlink(missing_ok=True)

    def snapshot(self) -> dict[str, Any]:
        """For tests and the Audio page: what is lowered now."""
        return {"active": self._active, "sessions": len(self._saved), "media": list(self._paused_media)}

