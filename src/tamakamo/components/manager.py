# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Component set: plan, download, verify, install, pause, resume, delete (architecture 6.2, DL-2 ... DL-14).

Layout inside the models folder (``components.models_dir``):

- ``<id>\\``: an installed component; an archive with a single top folder is unpacked so that folder
  becomes the component folder.
- ``.downloads\\<id>\\``: downloads in progress (``*.part``, ``*.part.json``); kept across pauses and
  restarts so downloads resume (DL-3), deleted after installation.
- ``.tmp-<id>-<random>\\``: unpacking; renamed into place only after every check (DL-4).
- ``installed.json``: states, hashes, GPU probe result (D9).

Nothing downloads before ``install`` is called, which the UI calls only after the user confirms (DL-2).
Components whose licence class is marked, and ``gpu_runtime``, need their own confirmation (DL-12).
"""

import logging
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from tamakamo.contracts.components import FetchResult, GpuProbeResult
from tamakamo.contracts.core import EventBus
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.events import ComponentPhase, ComponentProgress, ComponentStateChanged, Event
from tamakamo.components.catalog import Catalog, Component
from tamakamo.components.downloader import HttpDownloader, discard_partial, sha256_file
from tamakamo.components.installed import InstalledDb, InstalledRecord
from tamakamo.components.unpack import UnsafeArchiveError, extract_archive, single_root
from tamakamo.core.clock import CancelFlag
from tamakamo.core.paths import is_latin_path

log = logging.getLogger(__name__)

SPACE_MARGIN = 100 * 1024 * 1024
PROGRESS_INTERVAL_S = 0.25


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in value.split("."))


@dataclass(frozen=True, slots=True)
class InstallPlan:
    """What ``install`` would do. ``reason`` when not ``ok``: ``unknown_component``, ``unavailable``,
    ``needs_confirmation``, ``models_dir_not_latin`` or ``no_space``."""

    ok: bool
    component_ids: tuple[str, ...]
    download_bytes: int
    needed_bytes: int
    free_bytes: int
    reason: str | None = None
    needs_confirmation: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


@dataclass
class _Job:
    component: Component
    token: CancelFlag = field(default_factory=CancelFlag)
    intent: str = ""  # pause | cancel
    source_dir: Path | None = None
    future: Future[None] | None = None


class ComponentManager:
    """Contract ``ComponentStore`` plus the admin operations the Components page uses."""

    def __init__(
        self,
        catalog: Catalog,
        models_dir: Path,
        *,
        bus: EventBus | None = None,
        downloader: HttpDownloader | None = None,
        engine_versions: Mapping[str, str] | None = None,
        max_parallel: int = 2,
        now: Callable[[], str] = utc_now,
    ) -> None:
        self.catalog = catalog
        self.models_dir = models_dir
        self._bus = bus
        self._downloader = downloader or HttpDownloader()
        self._engine_versions = dict(engine_versions or {})
        self._now = now
        self._db = InstalledDb(models_dir)
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._transient: dict[str, ComponentPhase] = {}
        self._errors: dict[str, str] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_parallel, thread_name_prefix="component-download")

    # --- contract ComponentStore ------------------------------------------------------------------

    def path(self, component_id: str) -> Path | None:
        record = self._db.get(component_id)
        folder = self.models_dir / component_id
        if record is None or record.state != "installed" or not folder.is_dir():
            return None
        return folder

    def is_installed(self, component_id: str) -> bool:
        return self.path(component_id) is not None

    def gpu_probe(self) -> GpuProbeResult | None:
        return self._db.gpu_probe()

    def set_gpu_probe(self, result: GpuProbeResult) -> None:
        self._db.set_gpu_probe(result)

    # --- states -----------------------------------------------------------------------------------

    def state(self, component_id: str) -> ComponentPhase:
        with self._lock:
            transient = self._transient.get(component_id)
        if transient is not None:
            return transient
        record = self._db.get(component_id)
        if record is None:
            return "not_installed"
        if record.state == "damaged" or not (self.models_dir / component_id).is_dir():
            return "damaged"
        component = self.catalog.get(component_id)
        if component is not None and self._outdated(component, record):
            return "outdated"
        return "installed"

    def states(self) -> dict[str, ComponentPhase]:
        return {c.id: self.state(c.id) for c in self.catalog.components}

    def last_error(self, component_id: str) -> str | None:
        with self._lock:
            return self._errors.get(component_id)

    def available(self, component: Component) -> bool:
        """Outside ``min_engine`` … ``max_engine`` of its engine the component is unavailable."""
        if component.min_engine is None and component.max_engine is None:
            return True
        version = self._engine_versions.get(component.engine)
        if version is None:
            return False
        v = _version_tuple(version)
        if component.min_engine is not None and v < _version_tuple(component.min_engine):
            return False
        return not (component.max_engine is not None and v > _version_tuple(component.max_engine))

    @staticmethod
    def _outdated(component: Component, record: InstalledRecord) -> bool:
        """Decided by revision and SHA-256, never by name (DL-6)."""
        return record.revision != component.revision or record.sha256 != {f.name: f.sha256 for f in component.files}

    # --- planning and installation ----------------------------------------------------------------

    def plan(self, component_ids: Iterable[str], confirmed: Iterable[str] = ()) -> InstallPlan:
        ids = tuple(dict.fromkeys(component_ids))
        components = [self.catalog.get(cid) for cid in ids]
        unknown = tuple(cid for cid, c in zip(ids, components, strict=True) if c is None)
        known = [c for c in components if c is not None]
        download = sum(c.download_size for c in known)
        needed = sum(c.download_size + (c.installed_size or (2 * c.download_size if c.archive else 0)) for c in known)
        free = self._free_bytes()
        confirm = set(confirmed)
        needs = tuple(c.id for c in known if c.needs_confirmation and c.id not in confirm)

        def result(ok: bool, reason: str | None = None) -> InstallPlan:
            return InstallPlan(ok, ids, download, needed, free, reason, needs, unknown)

        if unknown:
            return result(False, "unknown_component")
        if any(not self.available(c) for c in known):
            return result(False, "unavailable")
        if needs:
            return result(False, "needs_confirmation")
        if not is_latin_path(self.models_dir):
            return result(False, "models_dir_not_latin")
        if needed + SPACE_MARGIN > free:
            return result(False, "no_space")
        return result(True)

    def install(self, component_ids: Iterable[str], confirmed: Iterable[str] = ()) -> InstallPlan:
        """Queue downloads after the user's confirmation. Installed, up-to-date components are skipped."""
        plan = self.plan(component_ids, confirmed)
        if not plan.ok:
            return plan
        for cid in plan.component_ids:
            if self.state(cid) == "installed":
                continue
            component = self.catalog.get(cid)
            assert component is not None
            self._queue(_Job(component))
        return plan

    def install_manual(self, component_id: str, source_dir: Path, confirmed: Iterable[str] = ()) -> InstallPlan:
        """Install from user-downloaded files in ``source_dir``, with the same checks (DL-14, INS-10)."""
        plan = self.plan([component_id], confirmed)
        if plan.ok:
            component = self.catalog.get(component_id)
            assert component is not None
            self._queue(_Job(component, source_dir=source_dir))
        return plan

    def pause(self, component_id: str) -> None:
        self._stop(component_id, "pause")

    def cancel(self, component_id: str) -> None:
        self._stop(component_id, "cancel")

    def resume(self, component_id: str) -> None:
        if self.state(component_id) == "paused":
            component = self.catalog.get(component_id)
            if component is not None:
                self._queue(_Job(component))

    def verify(self, component_id: str) -> ComponentPhase:
        """Re-hash every installed file; a mismatch marks the component damaged (DL-6)."""
        record = self._db.get(component_id)
        folder = self.models_dir / component_id
        if record is None:
            return "not_installed"
        self._set_transient(component_id, "verifying")
        ok = folder.is_dir()
        if ok:
            for rel, info in record.content.items():
                path = folder / rel
                if not path.is_file() or path.stat().st_size != info["size"] or sha256_file(path) != info["sha256"]:
                    ok = False
                    break
        self._db.set_state(component_id, "installed" if ok else "damaged")
        self._clear_transient(component_id)
        state = self.state(component_id)
        self._publish(ComponentStateChanged(component_id, state, None if ok else "check_failed"))
        return state

    def delete(self, component_id: str) -> None:
        self.cancel(component_id)
        shutil.rmtree(self.models_dir / component_id, ignore_errors=True)
        self._db.remove(component_id)
        self._publish(ComponentStateChanged(component_id, "not_installed"))

    def wait(self, timeout: float = 60.0) -> bool:
        """Wait until no job runs. For tests and shutdown."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                futures = [j.future for j in self._jobs.values() if j.future is not None]
            if not futures:
                return True
            for f in futures:
                try:
                    f.result(max(0.0, end - time.monotonic()))
                except Exception:  # noqa: BLE001 - job errors are already recorded
                    pass
        return False

    def close(self) -> None:
        """Pause running downloads (they resume after restart) and stop the workers."""
        with self._lock:
            ids = list(self._jobs)
        for cid in ids:
            self.pause(cid)
        self._executor.shutdown(wait=True, cancel_futures=True)

    # --- internals --------------------------------------------------------------------------------

    def _queue(self, job: _Job) -> None:
        cid = job.component.id
        with self._lock:
            if cid in self._jobs:
                return
            self._jobs[cid] = job
            self._errors.pop(cid, None)
            self._set_transient(cid, "queued")
            job.future = self._executor.submit(self._run, job)

    def _stop(self, component_id: str, intent: str) -> None:
        with self._lock:
            job = self._jobs.get(component_id)
            if job is None:
                if intent == "cancel" and self.state(component_id) == "paused":
                    self._discard_downloads(component_id)
                    self._clear_transient(component_id)
                    self._publish(ComponentStateChanged(component_id, self.state(component_id)))
                return
            job.intent = intent
        job.token.cancel()

    def _run(self, job: _Job) -> None:
        cid = job.component.id
        tmp: Path | None = None
        try:
            if job.token.cancelled:
                raise ProviderError("cancelled")
            downloads = self._acquire(job)
            self._set_transient(cid, "extracting")
            tmp = self.models_dir / f".tmp-{cid}-{uuid.uuid4().hex[:8]}"
            content_root = self._unpack(job.component, downloads, tmp)
            content = {
                p.relative_to(content_root).as_posix(): {"size": p.stat().st_size, "sha256": sha256_file(p)}
                for p in sorted(content_root.rglob("*"))
                if p.is_file()
            }
            final = self.models_dir / cid
            if final.exists():
                shutil.rmtree(final)
            content_root.replace(final)
            self._db.put(
                cid,
                InstalledRecord(
                    state="installed",
                    revision=job.component.revision,
                    sha256={f.name: f.sha256 for f in job.component.files},
                    installed_at=self._now(),
                    content=content,
                    manual=job.source_dir is not None,
                ),
            )
            self._discard_downloads(cid)
            self._finish(cid, None)
        except ProviderError as exc:
            if exc.code == "cancelled" and job.intent == "pause":
                self._finish(cid, None, paused=True)
            else:
                if exc.code == "cancelled" or exc.code == "check_failed":
                    self._discard_downloads(cid)
                self._finish(cid, exc.code)
        except UnsafeArchiveError:
            self._discard_downloads(cid)
            self._finish(cid, "unsafe_archive")
        except OSError as exc:
            log.warning("component %s failed: %s", cid, type(exc).__name__)
            self._finish(cid, "no_space" if getattr(exc, "errno", None) == 28 else "failed")
        except Exception:  # noqa: BLE001 - a job failure never stops the app (NFR-5)
            log.exception("component %s failed", cid)
            self._finish(cid, "failed")
        finally:
            if tmp is not None and tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)

    def _acquire(self, job: _Job) -> list[tuple[Path, FetchResult]]:
        """Download (or copy, for a manual install) and check every file."""
        component = job.component
        folder = self.models_dir / ".downloads" / component.id
        folder.mkdir(parents=True, exist_ok=True)
        total = component.download_size
        before = 0
        last_publish = 0.0
        out: list[tuple[Path, FetchResult]] = []
        self._set_transient(component.id, "downloading")

        def progress(done: int, _: int) -> None:
            nonlocal last_publish
            now = time.monotonic()
            if now - last_publish >= PROGRESS_INTERVAL_S or before + done >= total:
                last_publish = now
                self._publish(ComponentProgress(component.id, before + done, total))

        for f in component.files:
            dest = folder / f.name
            if job.source_dir is not None:
                result = self._copy_manual(job.source_dir, f.name, dest, f.size, f.sha256)
            else:
                result = self._fetch_any(f.sources, dest, f.sha256, f.size, progress, job.token)
            before += f.size
            out.append((dest, result))
        self._set_transient(component.id, "verifying")
        return out

    def _fetch_any(self, sources, dest, sha256, size, progress, token) -> FetchResult:  # type: ignore[no-untyped-def]
        last: ProviderError | None = None
        for url in sources:
            try:
                return self._downloader.fetch(url, dest, sha256=sha256, max_size=size, progress=progress, cancel=token)
            except ProviderError as exc:
                if exc.code == "cancelled":
                    raise
                last = exc
                log.info("source failed for %s: %s; trying the next one", dest.name, exc.code)
                if exc.code == "check_failed":
                    discard_partial(dest)
        assert last is not None
        raise last

    @staticmethod
    def _copy_manual(source_dir: Path, name: str, dest: Path, size: int, sha256: str) -> FetchResult:
        candidates = [source_dir / name] + sorted(source_dir.rglob(name))
        src = next((p for p in candidates if p.is_file()), None)
        if src is None:
            raise ProviderError("not_in_catalog", f"{name} not found in the chosen folder")
        if src.stat().st_size != size or sha256_file(src) != sha256:
            raise ProviderError("check_failed", f"{name} does not match the catalog")
        shutil.copyfile(src, dest)
        return FetchResult(dest, size, sha256)

    @staticmethod
    def _unpack(component: Component, downloads: list[tuple[Path, FetchResult]], tmp: Path) -> Path:
        tmp.mkdir(parents=True)
        if component.archive is not None:
            archive_path = downloads[0][0]
            extract_archive(archive_path, component.archive, tmp, component.extract)
            return tmp if component.extract else single_root(tmp)
        for path, _ in downloads:
            shutil.move(str(path), tmp / path.name)
        return tmp

    def _discard_downloads(self, component_id: str) -> None:
        shutil.rmtree(self.models_dir / ".downloads" / component_id, ignore_errors=True)

    def _finish(self, component_id: str, error: str | None, *, paused: bool = False) -> None:
        with self._lock:
            self._jobs.pop(component_id, None)
            if paused:
                self._transient[component_id] = "paused"
            else:
                self._transient.pop(component_id, None)
            if error is not None:
                self._errors[component_id] = error
        state = self.state(component_id)
        self._publish(ComponentStateChanged(component_id, state, error))

    def _set_transient(self, component_id: str, state: ComponentPhase) -> None:
        with self._lock:
            self._transient[component_id] = state
        self._publish(ComponentStateChanged(component_id, state))

    def _clear_transient(self, component_id: str) -> None:
        with self._lock:
            self._transient.pop(component_id, None)

    def _free_bytes(self) -> int:
        probe = self.models_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return shutil.disk_usage(probe).free

    def _publish(self, event: Event) -> None:
        if self._bus is not None:
            self._bus.publish(event)
