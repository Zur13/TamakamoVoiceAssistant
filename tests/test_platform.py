# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""platform: process launcher with Job objects, system check."""

import ctypes
import sys
import time
from pathlib import Path

from tamakamo.contracts.platform import GpuInfo, Limits, SystemCheckItem
from tamakamo.platform.process import JobProcessRunner
from tamakamo.platform.system import WindowsSystemProbe

PY = [sys.executable, "-X", "utf8", "-c"]


def run(code: str, *, stdin: bytes | None = b"", limits: Limits = Limits(timeout_s=30), env: dict | None = None):  # type: ignore[no-untyped-def]
    return JobProcessRunner().start([*PY, code], cwd=Path.cwd(), env=env or {}, stdin=stdin, limits=limits)


def test_output_lines_stdin_env_and_exit_code() -> None:
    h = run(
        "import os, sys; d = sys.stdin.read(); print('got', d.upper()); print(os.environ['TAMAKAMO_X']);"
        " print('warn', file=sys.stderr); sys.exit(4)",
        stdin="привет «ё»".encode(),
        env={"TAMAKAMO_X": "set"},
    )
    assert list(h.stdout_lines()) == ["got ПРИВЕТ «Ё»", "set"]
    assert list(h.stderr_lines()) == ["warn"]
    assert h.wait(10) == 4 and not h.timed_out


def test_no_shell_metacharacters_are_interpreted() -> None:
    h = run("import sys; print(sys.argv[1:])", stdin=b"")
    h2 = JobProcessRunner().start([*PY, "import sys; print(sys.argv[1:])", "a & echo injected", "| more"], cwd=Path.cwd(), env={}, stdin=b"", limits=Limits())
    assert list(h2.stdout_lines()) == ["['a & echo injected', '| more']"]
    h.wait(10)
    h2.wait(10)


def test_timeout_ends_the_tree_and_is_reported() -> None:
    start = time.monotonic()
    h = run("import time; time.sleep(60)", limits=Limits(timeout_s=1))
    assert h.wait(20) is not None and h.timed_out
    assert time.monotonic() - start < 10


def _alive(pid: int) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def test_kill_tree_ends_grandchildren() -> None:
    h = run(
        "import subprocess, sys, time;"
        " p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        " print(p.pid, flush=True); time.sleep(60)",
        limits=Limits(),
    )
    grandchild = int(next(iter(h.stdout_lines())))
    assert _alive(grandchild)
    h.kill_tree()
    assert h.wait(10) is not None
    deadline = time.monotonic() + 5
    while _alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(grandchild)


def test_leftover_processes_end_with_their_parent() -> None:
    h = run(
        "import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print(p.pid)",
        limits=Limits(),
    )
    grandchild = int(next(iter(h.stdout_lines())))
    assert h.wait(10) == 0
    deadline = time.monotonic() + 5
    while _alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(grandchild)


def test_long_lines_are_cut() -> None:
    h = run("print('x' * 5000)", limits=Limits(max_line_bytes=100))
    assert [len(line) for line in h.stdout_lines()] == [100]
    h.wait(10)


def test_crash_gives_no_dialog_and_a_failure_code() -> None:
    h = run("import ctypes; ctypes.memset(0, 0, 1)", limits=Limits(timeout_s=20))
    code = h.wait(20)
    assert code not in (None, 0) and not h.timed_out


# --- system check ---------------------------------------------------------------------------------


def test_system_check_reports_every_item(tmp_path: Path) -> None:
    probe = WindowsSystemProbe(lambda: tmp_path / "models", gpu_query=lambda: None)
    items = {i.id: i for i in probe.check()}
    assert list(items) == ["windows", "cpu", "ram", "disk", "gpu", "microphone_permission"]
    assert items["gpu"].status == "warning" and items["gpu"].advice == "system.advice.no_nvidia_gpu"
    assert all(i.status in ("ok", "warning", "failed") for i in items.values())
    assert all(not isinstance(v, str) or not v.count(" ") > 3 for i in items.values() for v in i.values.values())


def test_disk_shortage_blocks_and_small_gpu_warns(tmp_path: Path) -> None:
    gpu = GpuInfo("NVIDIA GeForce RTX 3050", "560.00", "sm_86", 8192, 7000)
    probe = WindowsSystemProbe(lambda: tmp_path, required_bytes=lambda: 10**18, gpu_query=lambda: gpu)
    items = {i.id: i for i in probe.check()}
    assert items["disk"].status == "failed" and items["disk"].advice == "system.advice.disk"
    assert items["gpu"].status == "warning" and items["gpu"].values["arch"] == "sm_86"


def test_states_the_machine_cannot_produce_are_injected(tmp_path: Path) -> None:
    """FRS-2 test switch."""
    denied = SystemCheckItem("microphone_permission", "failed", "system.advice.microphone_permission")
    probe = WindowsSystemProbe(lambda: tmp_path, inject={"microphone_permission": denied}, gpu_query=lambda: None)
    assert {i.id: i for i in probe.check()}["microphone_permission"] == denied


# --- audio host re-initialisation (D10, D31) ------------------------------------------------------------


def test_a_stalled_audio_reinitialisation_logs_where_every_thread_is(monkeypatch, caplog) -> None:  # type: ignore[no-untyped-def]
    """A re-initialisation that hangs names its phase and the threads' code locations, so the next hang
    can be traced from the log (the device-change hang of 2026-12-11 left nothing to go on)."""
    import logging
    import threading
    from types import SimpleNamespace

    from tamakamo.platform import audiohost

    monkeypatch.setattr(audiohost, "_sd", lambda: SimpleNamespace(_terminate=lambda: None, _initialize=lambda: None))
    release = threading.Event()

    class SlowHolder:
        def close_streams(self) -> None:
            release.wait(5)

        def reopen_streams(self) -> None:
            pass

    host = audiohost.PortAudioHost(stall_s=0.2)
    host.subscribe(SlowHolder())  # type: ignore[arg-type]
    with caplog.at_level(logging.INFO, logger="tamakamo.platform.audiohost"):
        worker = threading.Thread(target=host.reinitialize, name="audio-devices")
        worker.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any("stalled" in r.getMessage() for r in caplog.records):
            time.sleep(0.02)
        release.set()
        worker.join(5)
    stalled = next(r.getMessage() for r in caplog.records if "stalled" in r.getMessage())
    assert "closing the streams of SlowHolder" in stalled and "--- thread audio-devices" in stalled
    assert "close_streams" in stalled  # the code location where it waits
    assert any("audio re-initialised in" in r.getMessage() for r in caplog.records)
    with host.lock:  # re-entrant, for a holder that opens a stream during a re-initialisation
        with host.lock:
            assert host.generation == 1


def test_the_device_list_does_not_wait_for_a_slow_reinitialisation(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import threading

    from tamakamo.platform import audiohost

    monkeypatch.setattr(audiohost, "LIST_WAIT_S", 0.1)
    host = audiohost.PortAudioHost()
    host._last_devices = ["known"]  # type: ignore[list-item]
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with host.lock:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(5)
    started = time.monotonic()
    assert host.devices() == ["known"] and time.monotonic() - started < 2
    release.set()
    holder.join(5)
