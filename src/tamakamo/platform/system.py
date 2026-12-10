# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""System check (FRS-2, NFR-4): Windows, CPU, memory, models disk, GPU, microphone permission.

The other FRS-2 items come from their owners and are merged by ``ui``: LM Studio state (``llm``),
microphone in use, exclusive capture, capture mode and echo canceller (``input``), and the
``verified_on`` warning for the GPU architecture (the catalog's cuBLAS entry, ``components``).

``inject`` replaces items by id with given ones, the test switch of FRS-2 for states the machine
cannot produce.
"""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import winreg
from collections.abc import Callable, Mapping
from ctypes import wintypes
from pathlib import Path

from tamakamo.contracts.platform import GpuInfo, SystemCheckItem

MIN_CORES = 4
MIN_RAM_GIB = 8
MIN_VRAM_MIB = 12 * 1024
WINDOWS_11_BUILD = 22000
GIB = 1024**3

_MIC_CONSENT = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
_MIC_POLICY = r"SOFTWARE\Policies\Microsoft\Windows\AppPrivacy"


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def total_ram_bytes() -> int:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0
    return int(status.ullTotalPhys)


def _registry_value(root: int, key: str, name: str) -> str | int | None:
    try:
        with winreg.OpenKey(root, key) as handle:
            return winreg.QueryValueEx(handle, name)[0]
    except OSError:
        return None


def query_gpu(timeout: float = 10.0) -> GpuInfo | None:
    """The first NVIDIA GPU through ``nvidia-smi``; None without one or without the driver tool."""
    exe = shutil.which("nvidia-smi") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
    if not os.path.exists(exe):
        return None
    try:
        out = subprocess.run(  # noqa: S603 - fixed driver tool, no shell
            [exe, "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    fields = [f.strip() for f in out.stdout.strip().splitlines()[0].split(",")]
    if len(fields) < 5:
        return None
    name, driver, cap, total, free = fields[:5]
    arch = "sm_" + cap.replace(".", "") if cap and cap[0].isdigit() else cap
    try:
        return GpuInfo(name, driver, arch, int(float(total)), int(float(free)))
    except ValueError:
        return None


class WindowsSystemProbe:
    """Contract ``SystemProbe``."""

    def __init__(
        self,
        models_dir: Callable[[], Path],
        required_bytes: Callable[[], int] = lambda: 0,
        inject: Mapping[str, SystemCheckItem] | None = None,
        gpu_query: Callable[[], GpuInfo | None] = query_gpu,
    ) -> None:
        self._models_dir = models_dir
        self._required_bytes = required_bytes
        self._inject = dict(inject or {})
        self._gpu_query = gpu_query

    def gpu(self) -> GpuInfo | None:
        return self._gpu_query()

    def check(self) -> list[SystemCheckItem]:
        items = [
            self._windows(),
            self._cpu(),
            self._ram(),
            self._disk(),
            self._gpu_item(),
            self._microphone_permission(),
        ]
        return [self._inject.get(item.id, item) for item in items]

    # --- items ------------------------------------------------------------------------------------

    @staticmethod
    def _windows() -> SystemCheckItem:
        version = sys.getwindowsversion()
        arch = platform.machine()
        values = {"version": f"{version.major}.{version.minor}.{version.build}", "arch": arch}
        ok = version.build >= WINDOWS_11_BUILD and arch.upper() in ("AMD64", "X86_64")
        return SystemCheckItem("windows", "ok" if ok else "warning", None if ok else "system.advice.windows", values)

    @staticmethod
    def _cpu() -> SystemCheckItem:
        cores = os.cpu_count() or 0
        ok = cores >= MIN_CORES
        values = {"cores": cores, "min_cores": MIN_CORES}
        return SystemCheckItem("cpu", "ok" if ok else "warning", None if ok else "system.advice.cpu_below_minimum", values)

    @staticmethod
    def _ram() -> SystemCheckItem:
        total = total_ram_bytes()
        gib = round(total / GIB, 1)
        ok = total >= (MIN_RAM_GIB - 0.5) * GIB  # the reported total is a little below the installed size
        values = {"gib": gib, "min_gib": MIN_RAM_GIB}
        return SystemCheckItem("ram", "ok" if ok else "warning", None if ok else "system.advice.ram_below_minimum", values)

    def _disk(self) -> SystemCheckItem:
        probe = self._models_dir()
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        required = self._required_bytes()
        values = {"free_gib": round(free / GIB, 1), "required_gib": round(required / GIB, 1)}
        if free < required:
            return SystemCheckItem("disk", "failed", "system.advice.disk", values)
        if free < required + 5 * GIB:
            return SystemCheckItem("disk", "warning", "system.advice.disk", values)
        return SystemCheckItem("disk", "ok", None, values)

    def _gpu_item(self) -> SystemCheckItem:
        gpu = self.gpu()
        if gpu is None:
            return SystemCheckItem("gpu", "warning", "system.advice.no_nvidia_gpu")
        values = {
            "name": gpu.name,
            "driver": gpu.driver,
            "arch": gpu.arch,
            "vram_total_mib": gpu.vram_total_mib,
            "vram_free_mib": gpu.vram_free_mib,
            "min_vram_gib": MIN_VRAM_MIB // 1024,
        }
        if gpu.vram_total_mib < MIN_VRAM_MIB - 512:
            return SystemCheckItem("gpu", "warning", "system.advice.gpu_below_minimum", values)
        return SystemCheckItem("gpu", "ok", None, values)

    @staticmethod
    def _microphone_permission() -> SystemCheckItem:
        policy = _registry_value(winreg.HKEY_LOCAL_MACHINE, _MIC_POLICY, "LetAppsAccessMicrophone")
        general = _registry_value(winreg.HKEY_CURRENT_USER, _MIC_CONSENT, "Value")
        desktop = _registry_value(winreg.HKEY_CURRENT_USER, _MIC_CONSENT + r"\NonPackaged", "Value")
        values = {"general": str(general), "desktop_apps": str(desktop), "policy": str(policy)}
        denied = policy == 2 or general == "Deny" or desktop == "Deny"
        if denied:
            return SystemCheckItem("microphone_permission", "failed", "system.advice.microphone_permission", values)
        return SystemCheckItem("microphone_permission", "ok", None, values)
