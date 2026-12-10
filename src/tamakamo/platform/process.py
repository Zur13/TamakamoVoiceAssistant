# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Process launcher (contract ``ProcessRunner``; ARC-12, CMD-12, CMD-14, D28).

- No shell: ``argv`` goes to ``CreateProcess`` as a list; data never on the command line.
- Never elevated: the child gets the app's own token.
- Every child starts suspended, joins its own Job object with "kill on close" and "die on unhandled
  exception" (no Windows error dialog on a crash), then resumes; ``kill_tree`` ends the whole tree,
  and the app's exit closes the job handles, which ends every child (the Job object rule of
  section 6.6). When the main process exits, processes it left behind in its job are ended too, so a
  task is exactly its process tree.
- ``Limits.timeout_s`` ends the tree after that time; ``timed_out`` tells it apart from a crash.
- Output is read on two threads as UTF-8 lines (invalid bytes replaced); a line longer than
  ``Limits.max_line_bytes`` is cut.
"""

import ctypes
import os
import queue
import subprocess
import threading
from collections.abc import Iterator, Mapping
from ctypes import wintypes
from pathlib import Path
from typing import IO

from tamakamo.contracts.platform import Limits

CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9


class _BasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]  # fmt: skip


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimit),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_ntdll = ctypes.WinDLL("ntdll")
_kernel32.CreateJobObjectW.restype = wintypes.HANDLE
_kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
_kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
_ntdll.NtResumeProcess.restype = ctypes.c_long


def _create_job() -> int:
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
    )
    if not _kernel32.SetInformationJobObject(
        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info)
    ):
        error = ctypes.get_last_error()
        _kernel32.CloseHandle(job)
        raise ctypes.WinError(error)
    return job


_EOF = object()


class JobProcess:
    """Contract ``ProcessHandle``."""

    def __init__(self, popen: subprocess.Popen[bytes], job: int | None, limits: Limits) -> None:
        self._popen = popen
        self._job = job
        self._job_lock = threading.Lock()
        self._limits = limits
        self._stdout: queue.Queue[object] = queue.Queue()
        self._stderr: queue.Queue[object] = queue.Queue()
        self._readers = [
            threading.Thread(target=self._read, args=(popen.stdout, self._stdout), daemon=True, name=f"proc-{popen.pid}-out"),
            threading.Thread(target=self._read, args=(popen.stderr, self._stderr), daemon=True, name=f"proc-{popen.pid}-err"),
        ]
        for reader in self._readers:
            reader.start()
        self.timed_out = False
        self._timer: threading.Timer | None = None
        if limits.timeout_s is not None:
            self._timer = threading.Timer(limits.timeout_s, self._on_timeout)
            self._timer.daemon = True
            self._timer.start()

    @property
    def pid(self) -> int:
        return self._popen.pid

    def stdout_lines(self) -> Iterator[str]:
        return self._drain(self._stdout)

    def stderr_lines(self) -> Iterator[str]:
        return self._drain(self._stderr)

    def write_stdin(self, data: bytes) -> None:
        if self._popen.stdin is not None:
            self._popen.stdin.write(data)
            self._popen.stdin.flush()

    def close_stdin(self) -> None:
        if self._popen.stdin is not None and not self._popen.stdin.closed:
            try:
                self._popen.stdin.close()
            except OSError:
                pass

    def kill_tree(self) -> None:
        with self._job_lock:
            if self._job is not None:
                _kernel32.TerminateJobObject(self._job, 1)
            elif self._popen.poll() is None:
                self._popen.kill()

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            code = self._popen.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        for reader in self._readers:
            reader.join(5)
        if self._timer is not None:
            self._timer.cancel()
        self._close_job()  # ends anything the process left behind in its job
        return code

    def _on_timeout(self) -> None:
        if self._popen.poll() is None:
            self.timed_out = True
            self.kill_tree()

    def _close_job(self) -> None:
        with self._job_lock:
            if self._job is not None:
                _kernel32.CloseHandle(self._job)
                self._job = None

    def _read(self, stream: IO[bytes] | None, out: queue.Queue[object]) -> None:
        if stream is None:
            out.put(_EOF)
            return
        limit = self._limits.max_line_bytes
        try:
            for raw in stream:
                line = raw[:limit] if len(raw) > limit else raw
                out.put(line.decode("utf-8", errors="replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            out.put(_EOF)

    @staticmethod
    def _drain(q: queue.Queue[object]) -> Iterator[str]:
        while True:
            item = q.get()
            if item is _EOF:
                q.put(_EOF)  # later iterators end at once
                return
            yield item  # type: ignore[misc]

    def __del__(self) -> None:
        try:
            if self._popen.poll() is not None:
                self._close_job()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


class JobProcessRunner:
    """Contract ``ProcessRunner``. ``env`` is added to the app's environment (and overrides it)."""

    def start(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        stdin: bytes | None,
        limits: Limits,
    ) -> JobProcess:
        """Start ``argv``. ``stdin`` bytes are written and the pipe closed; None keeps the pipe open
        for ``write_stdin`` (pass ``b""`` for a child that must see end of input at once)."""
        if not argv:
            raise ValueError("argv is empty")
        full_env = dict(os.environ)
        full_env.update(env)
        popen = subprocess.Popen(  # noqa: S603 - no shell; argv comes from registered scripts only
            argv,
            cwd=str(cwd),
            env=full_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=CREATE_SUSPENDED | CREATE_NO_WINDOW,
        )
        job: int | None
        try:
            job = _create_job()
            if not _kernel32.AssignProcessToJobObject(job, int(popen._handle)):  # type: ignore[attr-defined]
                error = ctypes.get_last_error()
                _kernel32.CloseHandle(job)
                raise ctypes.WinError(error)
        except OSError:
            popen.kill()
            popen.wait()
            raise
        if _ntdll.NtResumeProcess(int(popen._handle)) != 0:  # type: ignore[attr-defined]
            _kernel32.TerminateJobObject(job, 1)
            _kernel32.CloseHandle(job)
            raise OSError("could not resume the child process")
        handle = JobProcess(popen, job, limits)
        if stdin is not None:
            threading.Thread(target=_feed, args=(handle, stdin), daemon=True, name=f"proc-{popen.pid}-in").start()
        return handle


def _feed(handle: JobProcess, data: bytes) -> None:
    try:
        if data:
            handle.write_stdin(data)
    except OSError:
        pass
    finally:
        handle.close_stdin()
