# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU probe (DL-8; stage 1 exit: "without cuBLAS the probe falls back to the CPU")."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tamakamo.contracts.components import GpuProbeResult
from tamakamo.contracts.platform import Limits
from tamakamo.input.gpu_probe import GpuProbe, ProbeVersions
from tamakamo.platform.process import JobProcessRunner

V = ProbeVersions(ctranslate2="4.9.2", cublas="12.9.2.10", driver="621.40", gpu="RTX 5090 Laptop", arch="sm_120")


class Store:
    """A ComponentStore with one installed GPU runtime folder."""

    def __init__(self, runtime: Path | None) -> None:
        self.runtime = runtime
        self.result: GpuProbeResult | None = None

    def path(self, component_id: str) -> Path | None:
        return self.runtime if component_id == "cublas" else None

    def is_installed(self, component_id: str) -> bool:
        return self.path(component_id) is not None

    def gpu_probe(self) -> GpuProbeResult | None:
        return self.result

    def set_gpu_probe(self, result: GpuProbeResult) -> None:
        self.result = result


class FakeHandle:
    def __init__(self, lines: list[str], code: int | None, timed_out: bool = False) -> None:
        self._lines, self._code, self.timed_out, self.killed = lines, code, timed_out, False

    def stdout_lines(self) -> Iterator[str]:
        return iter(self._lines)

    def wait(self, timeout: float | None = None) -> int | None:
        return self._code

    def kill_tree(self) -> None:
        self.killed = True


class FakeRunner:
    def __init__(self, handle: FakeHandle) -> None:
        self.handle = handle
        self.calls: list[tuple[list[str], Limits]] = []

    def start(self, argv, *, cwd, env, stdin, limits):  # type: ignore[no-untyped-def]
        self.calls.append((argv, limits))
        return self.handle


def decide(probe: GpuProbe, versions: ProbeVersions = V, model: Path | None = Path("model")):  # type: ignore[no-untyped-def]
    return probe.decide(versions=versions, gpu_runtime_id="cublas", model_dir=model)


def test_without_gpu_or_runtime_the_cpu_is_used_without_a_probe(tmp_path: Path) -> None:
    runner = FakeRunner(FakeHandle([], 0))
    no_gpu = GpuProbe(runner, Store(tmp_path))
    assert decide(no_gpu, ProbeVersions(None, None, None)).reason == "no_gpu"
    no_runtime = GpuProbe(runner, Store(None))
    decision = decide(no_runtime)
    assert (decision.device, decision.reason, decision.probed) == ("cpu", "no_runtime", False)
    assert runner.calls == []


@pytest.mark.parametrize(
    ("handle", "reason"),
    [
        (FakeHandle(['{"ok": false, "stage": "load", "error": "RuntimeError"}'], 3), "exception"),
        (FakeHandle([], None), "timeout"),
        (FakeHandle([], 1, timed_out=True), "timeout"),
        (FakeHandle(["Windows fatal exception: access violation"], 3221225477), "crash"),
    ],
)
def test_failures_fall_back_to_the_cpu_and_are_stored(tmp_path: Path, handle: FakeHandle, reason: str) -> None:
    store = Store(tmp_path)
    runner = FakeRunner(handle)
    decision = decide(GpuProbe(runner, store))
    assert (decision.device, decision.reason, decision.probed) == ("cpu", reason, True)
    assert store.result is not None and not store.result.ok and store.result.reason == reason
    assert (store.result.ctranslate2, store.result.cublas, store.result.driver) == ("4.9.2", "12.9.2.10", "621.40")
    argv, limits = runner.calls[0]
    assert "--cublas-dir" in argv and str(tmp_path) in argv
    assert limits.timeout_s is not None and limits.timeout_s >= 90  # DL-8


def test_success_uses_the_gpu_and_no_new_probe_until_versions_change(tmp_path: Path) -> None:
    store = Store(tmp_path)
    runner = FakeRunner(FakeHandle(['{"ok": true, "ctranslate2": "4.9.2"}'], 0))
    probe = GpuProbe(runner, store)
    assert decide(probe).device == "cuda" and len(runner.calls) == 1
    again = decide(probe)
    assert (again.device, again.probed) == ("cuda", False) and len(runner.calls) == 1
    decide(probe, ProbeVersions("4.9.2", "12.9.2.10", "622.00"))  # driver update
    assert len(runner.calls) == 2


def test_a_stored_failure_is_not_retried(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.result = GpuProbeResult(False, "2026-12-10T10:00:00Z", "crash", ctranslate2="4.9.2", cublas="12.9.2.10", driver="621.40")
    runner = FakeRunner(FakeHandle([], 0))
    decision = decide(GpuProbe(runner, store))
    assert (decision.device, decision.reason, decision.probed) == ("cpu", "crash", False) and runner.calls == []


# --- real child processes through the real launcher ------------------------------------------------


def test_live_probe_without_cublas_falls_back_to_the_cpu(tmp_path: Path) -> None:
    """The real probe entry point in a real child: the GPU runtime folder lacks the cuBLAS DLLs."""
    empty_runtime = tmp_path / "cublas"
    empty_runtime.mkdir()
    store = Store(empty_runtime)
    decision = decide(GpuProbe(JobProcessRunner(), store, python=sys.executable), model=tmp_path / "no-model")
    assert (decision.device, decision.reason, decision.probed) == ("cpu", "exception", True)
    assert store.result is not None and store.result.reason == "exception"


def test_live_crash_is_contained(tmp_path: Path) -> None:
    store = Store(tmp_path)
    crash = [sys.executable, "-c", "import ctypes; ctypes.memset(0, 0, 1)"]
    decision = decide(GpuProbe(JobProcessRunner(), store, command=crash))
    assert (decision.device, decision.reason) == ("cpu", "crash")
