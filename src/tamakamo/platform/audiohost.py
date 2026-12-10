# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``AudioHost``: the only owner of PortAudio initialisation (section 5.2 "PortAudio owner", D10, D31).

PortAudio freezes its device list when it initialises, so a new device, a removed one or a new Windows
default is invisible until it initialises again. ``DeviceWatcher`` notices such changes without
touching PortAudio (it compares the Windows multimedia device list, which is always current) and calls
``reinitialize``: the holders (microphone source, player) close their streams, PortAudio restarts, the
holders reopen, then ``audio.devices_changed`` follows.
"""

import ctypes
import logging
import threading
from collections.abc import Callable
from ctypes import wintypes

from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import AudioDevicesChanged
from tamakamo.contracts.platform import AudioDeviceInfo, AudioStreamHolder

log = logging.getLogger(__name__)

WASAPI = "Windows WASAPI"


def _sd():  # type: ignore[no-untyped-def]
    import sounddevice

    return sounddevice


class PortAudioHost:
    """Contract ``AudioHost``. Thread-safe; ``reinitialize`` is serialised."""

    def __init__(self, bus: EventBus | None = None) -> None:
        self._bus = bus
        self._holders: list[AudioStreamHolder] = []
        self._lock = threading.RLock()
        self.generation = 0
        """Grows with every re-initialisation; device indices are valid only within one generation."""

    def devices(self) -> list[AudioDeviceInfo]:
        """WASAPI endpoints with their full names; the defaults marked."""
        sd = _sd()
        with self._lock:
            apis = sd.query_hostapis()
            api_index = next((i for i, a in enumerate(apis) if a["name"] == WASAPI), None)
            if api_index is None:
                return []
            api = apis[api_index]
            out: list[AudioDeviceInfo] = []
            for index, dev in enumerate(sd.query_devices()):
                if dev["hostapi"] != api_index:
                    continue
                if dev["max_input_channels"] > 0:
                    out.append(AudioDeviceInfo(dev["name"], "input", index == api["default_input_device"],
                                               WASAPI, dev["max_input_channels"], int(dev["default_samplerate"])))  # fmt: skip
                if dev["max_output_channels"] > 0:
                    out.append(AudioDeviceInfo(dev["name"], "output", index == api["default_output_device"],
                                               WASAPI, dev["max_output_channels"], int(dev["default_samplerate"])))  # fmt: skip
            return out

    def device_index(self, kind: str, name: str | None) -> tuple[int, str, bool] | None:
        """PortAudio index, full name and ``is_default`` of a WASAPI endpoint: by exact name, or the
        default with ``name`` None. None if not listed."""
        sd = _sd()
        with self._lock:
            apis = sd.query_hostapis()
            api_index = next((i for i, a in enumerate(apis) if a["name"] == WASAPI), None)
            if api_index is None:
                return None
            api = apis[api_index]
            default = api["default_input_device"] if kind == "input" else api["default_output_device"]
            channels = "max_input_channels" if kind == "input" else "max_output_channels"
            for index, dev in enumerate(sd.query_devices()):
                if dev["hostapi"] != api_index or dev[channels] <= 0:
                    continue
                if (name is None and index == default) or (name is not None and dev["name"] == name):
                    return index, dev["name"], index == default
            return None

    def subscribe(self, holder: AudioStreamHolder) -> None:
        with self._lock:
            self._holders.append(holder)

    def reinitialize(self, direction: str = "input", default_changed: bool = True) -> None:
        sd = _sd()
        with self._lock:
            for holder in self._holders:
                try:
                    holder.close_streams()
                except Exception:  # noqa: BLE001 - one holder never blocks the others
                    log.exception("closing audio streams failed")
            try:
                sd._terminate()
            except Exception:  # noqa: BLE001 - a broken earlier init is replaced anyway
                pass
            sd._initialize()
            self.generation += 1
            for holder in self._holders:
                try:
                    holder.reopen_streams()
                except Exception:  # noqa: BLE001 - the holder retries on its own (watchdog)
                    log.exception("reopening audio streams failed")
        if self._bus is not None:
            self._bus.publish(AudioDevicesChanged(direction, default_changed))  # type: ignore[arg-type]


# --- change detection without PortAudio -----------------------------------------------------------

_winmm = ctypes.WinDLL("winmm")
_winmm.waveInGetNumDevs.restype = wintypes.UINT
_winmm.waveOutGetNumDevs.restype = wintypes.UINT
_WAVE_MAPPER = 0xFFFFFFFF
_DRVM_MAPPER_PREFERRED_GET = 0x2000 + 21


class _WaveCaps(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * 32),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


class _WaveOutCaps(ctypes.Structure):
    _fields_ = [*_WaveCaps._fields_, ("dwSupport", wintypes.DWORD)]


def _fingerprint(kind: str) -> tuple[tuple[str, ...], int]:
    """(device names, preferred device id) as the Windows multimedia layer sees them now."""
    count = _winmm.waveInGetNumDevs() if kind == "input" else _winmm.waveOutGetNumDevs()
    get_caps = _winmm.waveInGetDevCapsW if kind == "input" else _winmm.waveOutGetDevCapsW
    names = []
    for i in range(count):
        caps = _WaveCaps() if kind == "input" else _WaveOutCaps()
        if get_caps(i, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            names.append(caps.szPname)
    preferred = wintypes.DWORD(0xFFFFFFFF)
    flags = wintypes.DWORD(0)
    message = _winmm.waveInMessage if kind == "input" else _winmm.waveOutMessage
    message(wintypes.HANDLE(_WAVE_MAPPER), _DRVM_MAPPER_PREFERRED_GET, ctypes.byref(preferred), ctypes.byref(flags))
    return tuple(names), int(preferred.value)


class DeviceWatcher:
    """Polls the device list and the defaults; on a change calls ``on_change(direction, default_changed)``."""

    def __init__(self, on_change: Callable[[str, bool], None], interval_s: float = 1.0,
                 probe: Callable[[str], tuple[tuple[str, ...], int]] = _fingerprint) -> None:  # fmt: skip
        self._on_change = on_change
        self._interval = interval_s
        self._probe = probe
        self._stop = threading.Event()
        self._last = {kind: probe(kind) for kind in ("input", "output")}
        self._thread = threading.Thread(target=self._loop, name="audio-devices", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(5)

    def check(self) -> None:
        for kind in ("input", "output"):
            now = self._probe(kind)
            before = self._last[kind]
            if now != before:
                self._last[kind] = now
                log.info("audio %s devices changed", kind)
                try:
                    self._on_change(kind, now[1] != before[1] or now[0] != before[0])
                except Exception:  # noqa: BLE001
                    log.exception("handling a device change failed")

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.check()
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("device check failed")
