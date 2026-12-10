# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decides GPU or CPU for the data recogniser by a probe in a child process (DL-8, D14, section 6.2).

- No NVIDIA GPU, or ``gpu_runtime`` (cuBLAS) not installed: CPU, no probe.
- A stored result whose ctranslate2, cuBLAS and driver versions match the current ones is reused:
  no new probe until a version changes.
- Otherwise the probe runs through ``ProcessRunner`` with a timeout of at least 90 s. Exception,
  timeout or crash: CPU, with the reason stored in ``installed.json``. The GPU is never retried in the
  failed process, because the probe is the only process that touched it.
"""

import json
import logging
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from tamakamo.contracts.components import ComponentStore, GpuProbeResult
from tamakamo.contracts.platform import Limits, ProcessRunner

log = logging.getLogger(__name__)

PROBE_MODULE = "tamakamo.input.providers.faster_whisper.probe"
MIN_TIMEOUT_S = 90.0


@dataclass(frozen=True, slots=True)
class ProbeVersions:
    """What a stored result is valid for. ``driver`` None: no NVIDIA GPU."""

    ctranslate2: str | None
    cublas: str | None
    driver: str | None
    gpu: str | None = None
    arch: str | None = None


@dataclass(frozen=True, slots=True)
class DeviceDecision:
    """``reason`` with the CPU: ``no_gpu``, ``no_runtime``, ``no_model``, ``exception``, ``timeout``, ``crash``."""

    device: Literal["cuda", "cpu"]
    reason: str | None
    probed: bool
    result: GpuProbeResult | None = None


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class GpuProbe:
    """Runs the probe at most once per version set; thread-safe, one probe at a time."""

    def __init__(
        self,
        runner: ProcessRunner,
        components: ComponentStore,
        *,
        python: str = sys.executable,
        timeout_s: float = 120.0,
        cwd: Path | None = None,
        command: Sequence[str] | None = None,
    ) -> None:
        """``command`` replaces ``[python, -X, utf8, -m, PROBE_MODULE]`` (tests, other interpreters)."""
        self._runner = runner
        self._components = components
        self._timeout_s = max(MIN_TIMEOUT_S, timeout_s)
        self._cwd = cwd or Path.cwd()
        self._command = list(command) if command else [python, "-X", "utf8", "-m", PROBE_MODULE]
        self._lock = threading.Lock()
        self.running = False
        """True while a probe runs; the Components page shows its progress (DL-8)."""

    def decide(
        self,
        *,
        versions: ProbeVersions,
        gpu_runtime_id: str | None,
        model_dir: Path | None,
        compute_type: str = "int8_float16",
        language: str = "en",
    ) -> DeviceDecision:
        if versions.driver is None:
            return DeviceDecision("cpu", "no_gpu", probed=False)
        runtime_dir = self._components.path(gpu_runtime_id) if gpu_runtime_id else None
        if runtime_dir is None:
            return DeviceDecision("cpu", "no_runtime", probed=False)
        with self._lock:
            stored = self._components.gpu_probe()
            if stored is not None and (stored.ctranslate2, stored.cublas, stored.driver) == (
                versions.ctranslate2,
                versions.cublas,
                versions.driver,
            ):
                return DeviceDecision("cuda" if stored.ok else "cpu", stored.reason, probed=False, result=stored)
            if model_dir is None:
                return DeviceDecision("cpu", "no_model", probed=False)
            result = self._run(runtime_dir, model_dir, compute_type, language, versions)
            self._components.set_gpu_probe(result)
        log.info("GPU probe: ok=%s reason=%s", result.ok, result.reason)
        return DeviceDecision("cuda" if result.ok else "cpu", result.reason, probed=True, result=result)

    def _run(self, runtime_dir: Path, model_dir: Path, compute_type: str, language: str, versions: ProbeVersions) -> GpuProbeResult:
        argv = [
            *self._command,
            "--model", str(model_dir),
            "--cublas-dir", str(runtime_dir),
            "--compute-type", compute_type,
            "--language", language,
        ]  # fmt: skip

        def done(ok: bool, reason: str | None) -> GpuProbeResult:
            return GpuProbeResult(
                ok=ok,
                at=_utc_now(),
                reason=reason,  # type: ignore[arg-type]
                gpu=versions.gpu,
                arch=versions.arch,
                ctranslate2=versions.ctranslate2,
                cublas=versions.cublas,
                driver=versions.driver,
            )

        self.running = True
        try:
            handle = self._runner.start(
                argv, cwd=self._cwd, env={"PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1"}, stdin=b"", limits=Limits(timeout_s=self._timeout_s)
            )
            lines = list(handle.stdout_lines())
            code = handle.wait(self._timeout_s + 30)
            if code is None:
                handle.kill_tree()
                return done(False, "timeout")
            if getattr(handle, "timed_out", False):
                return done(False, "timeout")
            report = _last_json(lines)
            if code == 0 and report is not None and report.get("ok") is True:
                return done(True, None)
            if report is not None and report.get("ok") is False:
                log.info("GPU probe failed at %s: %s", report.get("stage"), report.get("error"))
                return done(False, "exception")
            return done(False, "crash")
        except OSError:
            log.exception("GPU probe could not start")
            return done(False, "crash")
        finally:
            self.running = False


def _last_json(lines: list[str]) -> dict[str, object] | None:
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                return None
            return value if isinstance(value, dict) else None
    return None
