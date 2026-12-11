# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Script registry and script runner (architecture 4.4 and 6.6; CMD-11 ... CMD-15, CMD-26, D28).

- Scripts are registered in ``scripts.yaml``; a command names a registered script, never a file.
- The interpreter follows the extension: ``.ps1`` -> ``powershell.exe -NoProfile -File`` (the execution
  policy is not bypassed), ``.cmd``/``.bat`` -> ``cmd.exe /d /c``, ``.py`` -> the app's interpreter,
  ``.exe`` directly. No shell; data only on standard input or in ``TAMAKAMO_DATA`` (UTF-8), never on the
  command line (CMD-12).
- The file's SHA-256 must match the confirmed one at every start (CMD-15).
- At most one process per registered script, foreground or background (D28).
"""

import copy
import hashlib
import logging
import re
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tamakamo.contracts.commands import (
    ActionCall,
    ActionDone,
    ActionError,
    ActionEvent,
    ActionSay,
    ActionShow,
    ScriptDraft,
    ScriptInfo,
)
from tamakamo.contracts.platform import Limits, ProcessHandle, ProcessRunner
from tamakamo.core.files import FileError, atomic_write_text, dump_yaml, load_yaml, load_yaml_file

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
DATA_ENV = "TAMAKAMO_DATA"
OUTPUT_KINDS = ("say", "show", "ignore")
SCRIPT_TYPES = (".ps1", ".cmd", ".bat", ".py", ".exe")
MAX_TIMEOUT_S = 24 * 3600
_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ScriptRecord:
    id: str
    title: str
    argv: tuple[str, ...]
    cwd: str | None
    timeout_s: float
    data_via: str  # stdin | env
    output: str  # say | show | ignore
    output_language: str | None
    confirmed_sha256: str | None
    confirmed_at: str | None = None

    @property
    def path(self) -> Path:
        return Path(self.argv[0])


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command_line(record: ScriptRecord, python: str = sys.executable) -> list[str]:
    """The full command line shown at registration (CMD-11) and used at start."""
    path = record.argv[0]
    args = list(record.argv[1:])
    suffix = Path(path).suffix.lower()
    if suffix == ".ps1":
        return ["powershell.exe", "-NoProfile", "-File", path, *args]
    if suffix in (".cmd", ".bat"):
        return ["cmd.exe", "/d", "/c", path, *args]
    if suffix == ".py":
        return [python, "-X", "utf8", path, *args]
    if suffix == ".exe":
        return [path, *args]
    raise ValueError(f"unsupported script type {suffix or '(none)'}")


def checksum_state(record: ScriptRecord) -> str | None:
    """None when the file exists and matches its confirmation; else ``missing`` or ``changed`` (CMD-15)."""
    if not record.path.is_file():
        return "missing"
    if record.confirmed_sha256 is None or file_sha256(record.path) != record.confirmed_sha256:
        return "changed"
    return None


class ScriptsFile:
    """``scripts.yaml`` with last-valid semantics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._scripts: dict[str, ScriptRecord] = {}
        self.errors: list[FileError] = []

    def get(self, script_id: str) -> ScriptRecord | None:
        return self._scripts.get(script_id)

    def all(self) -> list[ScriptRecord]:
        return list(self._scripts.values())

    def raw_records(self) -> list[dict[str, Any]]:
        """The scripts as written in the file, for an edit and ``save``."""
        try:
            data = load_yaml_file(self.path).data
        except (FileError, OSError):
            return []
        if not isinstance(data, Mapping) or not isinstance(data.get("scripts"), list):
            return []
        return [copy.deepcopy(dict(r)) for r in data["scripts"] if isinstance(r, Mapping)]

    def save(self, records: list[Mapping[str, Any]]) -> list[FileError]:
        """Validate and write the whole registry (the Commands page); nothing is written on errors."""
        text = dump_yaml({"version": FORMAT_VERSION, "scripts": [copy.deepcopy(dict(r)) for r in records]})
        scripts, errors = self._parse(load_yaml(text))
        if errors:
            return errors
        atomic_write_text(self.path, text)
        self._scripts, self.errors = scripts, []
        return []

    def load(self) -> list[FileError]:
        if not self.path.exists():
            self._scripts, self.errors = {}, []
            return []
        try:
            doc = load_yaml_file(self.path)
        except FileError as exc:
            self.errors = [exc]
            return self.errors
        scripts, errors = self._parse(doc)
        self.errors = errors
        for error in errors:
            log.warning("scripts file invalid: %s", error)
        if not errors:
            self._scripts = scripts
        return errors

    def _parse(self, doc: Any) -> tuple[dict[str, ScriptRecord], list[FileError]]:
        errors: list[FileError] = []
        data = doc.data or {}

        def err(key: str, message: str) -> None:
            errors.append(FileError(self.path, f"{key}: {message}", doc.line(key)))

        if not isinstance(data, Mapping) or data.get("version") != FORMAT_VERSION:
            err("version", f"expected version: {FORMAT_VERSION}")
            return {}, errors
        scripts: dict[str, ScriptRecord] = {}
        for i, raw in enumerate(data.get("scripts") or []):
            where = f"scripts[{i}]"
            record = _parse_script(raw, where, err)
            if record is not None:
                if record.id in scripts:
                    err(f"{where}.id", "duplicate id")
                scripts[record.id] = record
        return scripts, errors


def _parse_script(raw: Any, where: str, err: Callable[[str, str], None]) -> ScriptRecord | None:
    if not isinstance(raw, Mapping):
        err(where, "expected a mapping")
        return None
    sid, argv = raw.get("id"), raw.get("argv")
    if not isinstance(sid, str) or not _ID.match(sid):
        err(f"{where}.id", "expected an id")
        return None
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        err(f"{where}.argv", "expected a list: the script path, then fixed arguments")
        return None
    timeout = raw.get("timeout_s", 30)
    data_via = raw.get("data_via", "stdin")
    output = raw.get("output", "say")
    confirmed = raw.get("confirmed") or {}
    ok = True
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        err(f"{where}.timeout_s", "expected a positive number of seconds")
        ok = False
    if data_via not in ("stdin", "env"):
        err(f"{where}.data_via", "expected stdin or env")
        ok = False
    if output not in OUTPUT_KINDS:
        err(f"{where}.output", "expected say, show or ignore")
        ok = False
    try:
        command_line(ScriptRecord(sid, "", tuple(argv), None, 1, "stdin", "say", None, None))
    except ValueError as exc:
        err(f"{where}.argv", str(exc))
        ok = False
    if not ok:
        return None
    return ScriptRecord(
        id=sid,
        title=str(raw.get("title", sid)),
        argv=tuple(argv),
        cwd=raw.get("cwd"),
        timeout_s=float(timeout),
        data_via=data_via,
        output=output,
        output_language=raw.get("output_language"),
        confirmed_sha256=confirmed.get("sha256") if isinstance(confirmed, Mapping) else None,
        confirmed_at=str(confirmed.get("at")) if isinstance(confirmed, Mapping) and confirmed.get("at") else None,
    )


# --- runner ---------------------------------------------------------------------------------------


@dataclass
class Running:
    """One running script process."""

    script: ScriptRecord
    request_id: str
    background: bool
    handle: ProcessHandle
    killed_for: str | None = None  # stop | restart | task_stop | exit
    lines: list[str] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)


class TaskListener:
    """What the runner tells the dispatcher about background tasks."""

    def task_line(self, task_id: str, line: str, shown: bool) -> None: ...

    def task_ended(self, task_id: str, status: str, code: str | None) -> None:
        """``status``: done, error (with ``script_failed``/``script_timeout``) or interrupted."""
        ...


class ScriptRunner:
    """Starts, tracks and ends script processes through ``ProcessRunner``."""

    def __init__(self, runner: ProcessRunner, *, python: str = sys.executable, listener: TaskListener | None = None) -> None:
        self._runner = runner
        self._python = python
        self.listener = listener
        self._lock = threading.Lock()
        self._running: dict[str, Running] = {}

    def is_running(self, script_id: str) -> bool:
        with self._lock:
            return script_id in self._running

    def running(self) -> list[Running]:
        with self._lock:
            return list(self._running.values())

    def by_request(self, request_id: str) -> Running | None:
        with self._lock:
            return next((r for r in self._running.values() if r.request_id == request_id), None)

    def kill(self, running: Running, reason: str, wait: float = 10.0) -> None:
        running.killed_for = running.killed_for or reason
        running.handle.kill_tree()
        running.done.wait(wait)

    def kill_foreground(self, reason: str = "stop") -> None:
        """Stop and manual Stop: every foreground tree, muted ones included (CMD-22)."""
        for running in self.running():
            if not running.background:
                self.kill(running, reason, wait=0)

    def kill_all(self, reason: str = "exit") -> None:
        for running in self.running():
            self.kill(running, reason)

    # --- the script.run action ----------------------------------------------------------------------

    def run_action(self, call: ActionCall, ctx: Any, scripts: Any) -> Iterator[ActionEvent]:
        params = call.params
        script: ScriptRecord | None = scripts.get(str(params.get("script", "")))
        if script is None:
            yield ActionError("not_ready", "script not registered")
            return
        if checksum_state(script) is not None:
            yield ActionError("not_ready", "script changed or missing since confirmation")
            return
        background = params.get("run", "foreground") == "background"
        with self._lock:
            old = self._running.get(script.id)
        if old is not None:
            if params.get("if_running", "refuse") != "restart":
                yield ActionError("busy")
                return
            if not old.background:
                ctx.interrupt(old.request_id)
            self.kill(old, "restart")
        timeout = params.get("timeout_s") if background else script.timeout_s
        data = call.data.text if call.data is not None and call.data.text else ""
        env = {"PYTHONUTF8": "1"}
        stdin = b""
        if script.data_via == "env":
            env[DATA_ENV] = data
        else:
            stdin = data.encode("utf-8")
        try:
            handle = self._runner.start(
                command_line(script, self._python),
                cwd=Path(script.cwd) if script.cwd else script.path.parent,
                env=env,
                stdin=stdin,
                limits=Limits(timeout_s=float(timeout) if timeout else None),
            )
        except (OSError, ValueError):
            log.warning("script %s could not start", script.id)
            yield ActionError("script_failed", "could not start")
            return
        running = Running(script, ctx.request_id, background, handle)
        with self._lock:
            self._running[script.id] = running
        if background:
            threading.Thread(target=self._watch_task, args=(running,), daemon=True, name=f"task-{script.id}").start()
            yield ActionDone()
            return
        ctx.cancel.on_cancel(lambda: self.kill(running, "stop", wait=0))
        try:
            for line in handle.stdout_lines():
                running.lines.append(line)
                if script.output == "say":
                    yield ActionSay(line, script.output_language)
                elif script.output == "show":
                    yield ActionShow(line)
            code = handle.wait()
        finally:
            self._finish(running)
        if running.killed_for is not None:
            return  # stopped or restarted: interrupted, never an error (CMD-22, section 6.6)
        if getattr(handle, "timed_out", False):
            yield ActionError("script_timeout")
        elif code != 0:
            yield ActionError("script_failed", f"exit code {code}")
        else:
            yield ActionDone()

    def _watch_task(self, running: Running) -> None:
        handle = running.handle
        try:
            for line in handle.stdout_lines():
                running.lines.append(line)
                del running.lines[:-100]
                if self.listener is not None and running.script.output != "ignore":
                    self.listener.task_line(running.request_id, line, True)
            code = handle.wait()
        finally:
            self._finish(running)
        if self.listener is None:
            return
        if running.killed_for is not None:
            self.listener.task_ended(running.request_id, "interrupted", None)
        elif getattr(handle, "timed_out", False):
            self.listener.task_ended(running.request_id, "error", "script_timeout")
        elif code != 0:
            self.listener.task_ended(running.request_id, "error", "script_failed")
        else:
            self.listener.task_ended(running.request_id, "done", None)

    def _finish(self, running: Running) -> None:
        with self._lock:
            if self._running.get(running.script.id) is running:
                del self._running[running.script.id]
        running.done.set()


# --- the registry on the Commands page (CMD-11, CMD-15, SEC-4) --------------------------------------


def _script_id(title: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "script"
    if not _ID.match(base):
        base = "script"
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


class ScriptRegistry:
    """Contract ``ScriptsAdmin``. Validates a registration, shows its full command line and the file's
    checksum, and writes it to ``scripts.yaml`` with the checksum the user confirmed."""

    def __init__(
        self,
        file: ScriptsFile,
        runner: ScriptRunner,
        *,
        commands: Callable[[], list[tuple[str, str]]],
        python: str = sys.executable,
        now: Callable[[], datetime] = datetime.now,
        changed: Callable[[], None] = lambda: None,
    ) -> None:
        """``commands``: (command id, script id) of every ``script.run`` command; ``changed`` runs after a
        write (commands' readiness may change)."""
        self._file = file
        self._runner = runner
        self._commands = commands
        self._python = python
        self._now = now
        self._changed = changed

    def listing(self) -> list[ScriptInfo]:
        users: dict[str, list[str]] = {}
        for command_id, script_id in self._commands():
            users.setdefault(script_id, []).append(command_id)
        out = []
        for record in self._file.all():
            out.append(ScriptInfo(
                record.id, record.title, str(record.path), tuple(record.argv[1:]), record.cwd, record.timeout_s,
                record.data_via, record.output, record.output_language, tuple(command_line(record, self._python)),
                record.confirmed_sha256, record.confirmed_at, checksum_state(record), tuple(users.get(record.id, ())),
                self._runner.is_running(record.id),
            ))  # fmt: skip
        return out

    def prepare(self, draft: Mapping[str, Any], original_id: str | None) -> ScriptDraft:
        records = self._file.raw_records()
        if original_id is not None and not any(r.get("id") == original_id for r in records):
            return ScriptDraft({}, (), None, ("no_script",))
        errors: list[str] = []
        title = str(draft.get("title") or "").strip()
        if not title:
            errors.append("title")
        path_text = str(draft.get("path") or "").strip().strip('"')
        path = Path(path_text) if path_text else None
        if path is None or not path.is_absolute():
            errors.append("path_absolute")
        elif path.suffix.lower() not in SCRIPT_TYPES:
            errors.append("path_type")
        elif not path.is_file():
            errors.append("path_missing")
        args = draft.get("args") or []
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            errors.append("args")
            args = []
        cwd = str(draft.get("cwd") or "").strip().strip('"') or None
        if cwd is not None and (not Path(cwd).is_absolute() or not Path(cwd).is_dir()):
            errors.append("cwd")
        timeout = draft.get("timeout_s", 30)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT_S:
            errors.append("timeout_s")
            timeout = 30
        data_via = draft.get("data_via", "stdin")
        if data_via not in ("stdin", "env"):
            errors.append("data_via")
        output = draft.get("output", "say")
        if output not in OUTPUT_KINDS:
            errors.append("output")
        language = draft.get("output_language") or None
        if language is not None and (not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8})*", language)):
            errors.append("output_language")
        taken = {str(r.get("id")) for r in records if r.get("id") != original_id}
        script_id = original_id or _script_id(title, taken)
        record: dict[str, Any] = {
            "id": script_id, "title": title, "argv": [str(path) if path else path_text, *args],
            "timeout_s": timeout, "data_via": data_via, "output": output,
        }  # fmt: skip
        if cwd:
            record["cwd"] = cwd
        if language:
            record["output_language"] = language
        line: tuple[str, ...] = ()
        if not errors:
            line = tuple(command_line(ScriptRecord(script_id, title, tuple(record["argv"]), cwd, float(timeout),
                                                   data_via, output, language, None), self._python))  # fmt: skip
        sha = None
        if not errors and path is not None:
            try:
                sha = file_sha256(path)
            except OSError:
                errors.append("path_missing")
        return ScriptDraft(record, line, sha, tuple(errors))

    def save(self, draft: ScriptDraft, original_id: str | None) -> tuple[str, ...]:
        if draft.errors:
            return draft.errors
        path = Path(str(draft.record["argv"][0]))
        try:
            if file_sha256(path) != draft.sha256:
                return ("file_changed",)
        except OSError:
            return ("path_missing",)
        record = dict(draft.record)
        record["confirmed"] = {"at": self._now().isoformat(timespec="seconds"), "sha256": draft.sha256}
        records = [r for r in self._file.raw_records() if r.get("id") != (original_id or record["id"])]
        if original_id is None and any(r.get("id") == record["id"] for r in records):
            return ("duplicate_id",)
        errors = self._file.save([*records, record])
        if errors:
            return tuple(str(e).split(": ", 1)[-1] for e in errors)
        log.info("script %s registered", record["id"])
        self._changed()
        return ()

    def delete(self, script_id: str) -> bool:
        records = self._file.raw_records()
        kept = [r for r in records if r.get("id") != script_id]
        if len(kept) == len(records) or self._file.save(kept):
            return False
        log.info("script %s removed", script_id)
        self._changed()
        return True
