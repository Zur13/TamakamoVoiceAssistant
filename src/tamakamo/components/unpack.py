# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Confined unpacking (DL-4, SEC-6): nothing is written outside the destination; no archive code runs.

Refused: absolute paths, drive letters, ``..`` parts, links and device files. With an ``extract`` list
only the named members are unpacked, each to the top of the destination (the cuBLAS wheel keeps its
DLLs under ``nvidia/cublas/bin``).
"""

import shutil
import stat
import tarfile
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath


class UnsafeArchiveError(Exception):
    """The archive tried to write outside its folder or holds links or devices."""


def _safe_parts(name: str) -> tuple[str, ...]:
    normalised = name.replace("\\", "/")
    path = PurePosixPath(normalised)
    if path.is_absolute() or normalised.startswith("/") or (len(normalised) > 1 and normalised[1] == ":"):
        raise UnsafeArchiveError(f"absolute path in archive: {name}")
    parts = tuple(p for p in path.parts if p not in ("", "."))
    if any(p == ".." for p in parts):
        raise UnsafeArchiveError(f"path leaves the folder: {name}")
    if any(":" in p for p in parts):
        raise UnsafeArchiveError(f"drive or stream name in archive path: {name}")
    return parts


def _wanted(parts: tuple[str, ...], members: Sequence[str]) -> str | None:
    """With an extract list: the target name if this member is listed (by full path or base name)."""
    full = "/".join(parts)
    for member in members:
        if member == full or member == parts[-1]:
            return parts[-1]
    return None


def extract_archive(archive: Path, fmt: str, dest: Path, members: Sequence[str] = ()) -> list[Path]:
    """Unpack into ``dest`` (created); returns the written files. Raises ``UnsafeArchiveError``."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    written: list[Path] = []

    def target_for(name: str) -> Path | None:
        parts = _safe_parts(name)
        if not parts:
            return None
        if members:
            wanted = _wanted(parts, members)
            if wanted is None:
                return None
            parts = (wanted,)
        target = root.joinpath(*parts)
        if not target.resolve().is_relative_to(root):
            raise UnsafeArchiveError(f"path leaves the folder: {name}")
        return target

    if fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise UnsafeArchiveError(f"link in archive: {info.filename}")
                if info.is_dir():
                    _safe_parts(info.filename)
                    continue
                target = target_for(info.filename)
                if target is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                written.append(target)
    elif fmt in ("tar.bz2", "tar.gz", "tar.xz"):
        with tarfile.open(archive, "r:" + fmt.split(".")[1]) as tf:
            for info in tf:
                if info.issym() or info.islnk():
                    raise UnsafeArchiveError(f"link in archive: {info.name}")
                if not (info.isfile() or info.isdir()):
                    raise UnsafeArchiveError(f"special file in archive: {info.name}")
                if info.isdir():
                    _safe_parts(info.name)
                    continue
                target = target_for(info.name)
                if target is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(info)
                if src is None:
                    raise UnsafeArchiveError(f"unreadable member: {info.name}")
                with src, target.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                written.append(target)
    else:
        raise ValueError(f"unknown archive format {fmt}")
    if members:
        names = {p.name for p in written}
        missing = {m for m in members if PurePosixPath(m).name not in names}
        if missing:
            raise UnsafeArchiveError(f"listed members missing from the archive: {sorted(missing)}")
    return written


def single_root(folder: Path) -> Path:
    """If ``folder`` holds exactly one sub-folder and nothing else, that sub-folder; else ``folder``.

    Vosk archives wrap the model in a top folder; the component folder is the model itself.
    """
    entries = list(folder.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return folder
