# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's own downloader (D8, DL-3, DL-4, DL-9): ``*.part`` plus ``*.part.json``, resume by ``Range``.

Every attempt requests the original URL, so an expired signed redirect target is simply fetched again.
The system proxy applies (``urllib`` reads the Windows proxy settings). Size and SHA-256 are checked
before the file gets its final name; a mismatching file is deleted.
"""

import errno
import hashlib
import http.client
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.components import FetchResult
from tamakamo.contracts.errors import ProviderError

CHUNK = 1 << 20
READ_CHUNK = 256 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _part_paths(dest: Path) -> tuple[Path, Path]:
    return dest.with_name(dest.name + ".part"), dest.with_name(dest.name + ".part.json")


def discard_partial(dest: Path) -> None:
    """Delete the partial file and its record (cancel, or a failed check)."""
    for path in _part_paths(dest):
        path.unlink(missing_ok=True)


def _classify(exc: BaseException) -> ProviderError:
    """Distinct errors for no network, an unreachable host and HTTP failures (DL-9)."""
    if isinstance(exc, urllib.error.HTTPError):
        return ProviderError("http", str(exc.code))
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, socket.gaierror):
        return ProviderError("no_network", "name resolution failed")
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return ProviderError("host_unreachable", "timed out")
    if isinstance(reason, OSError) and reason.errno in (errno.ENETUNREACH, errno.ENETDOWN, 10050, 10051):
        return ProviderError("no_network", "network unreachable")
    return ProviderError("host_unreachable", type(reason).__name__)


class HttpDownloader:
    """Contract ``Downloader``."""

    def __init__(self, user_agent: str = "Tamakamo", timeout: float = 60.0, opener: urllib.request.OpenerDirector | None = None) -> None:
        self._user_agent = user_agent
        self._timeout = timeout
        self._opener = opener or urllib.request.build_opener()

    def fetch(
        self,
        url: str,
        dest: Path,
        *,
        sha256: str | None,
        max_size: int,
        progress: Callable[[int, int], None] | None = None,
        cancel: CancelToken | None = None,
    ) -> FetchResult:
        part, record = _part_paths(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha256 and sha256_file(dest) == sha256:
            return FetchResult(dest, dest.stat().st_size, sha256)

        have = self._resumable_bytes(part, record, sha256, max_size)
        record.write_text(json.dumps({"sha256": sha256, "max_size": max_size, "url": url}), encoding="utf-8")
        headers = {"User-Agent": self._user_agent, "Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(url, headers=headers)
        resumed = False
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                status = response.status
                stated: int | None  # the length the server announced, if any
                if status == 206 and have:
                    resumed = True
                    stated = _total_from_content_range(response.headers.get("Content-Range"))
                elif status == 200:
                    have = 0  # the server ignored Range: start again
                    length = response.headers.get("Content-Length")
                    stated = int(length) if length and length.isdigit() else None
                else:
                    raise ProviderError("http", str(status))
                total = stated if stated is not None else max_size
                if total > max_size:
                    discard_partial(dest)
                    raise ProviderError("too_large", f"{total} > {max_size}")
                with part.open("ab" if resumed else "wb") as out:
                    done = have
                    while True:
                        if cancel is not None and cancel.cancelled:
                            raise ProviderError("cancelled")
                        chunk = response.read1(READ_CHUNK)  # what has arrived: pause stays responsive
                        if not chunk:
                            break
                        done += len(chunk)
                        if done > max_size:
                            out.close()
                            discard_partial(dest)
                            raise ProviderError("too_large", f"more than {max_size} bytes")
                        out.write(chunk)
                        if progress is not None:
                            progress(done, total)
                if stated is not None and done < stated:
                    # The connection ended early: keep the part for the next attempt (DL-3).
                    raise ProviderError("host_unreachable", "connection closed before the end")
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:  # nothing left to fetch: the part may already be complete
                pass
            else:
                raise _classify(exc) from None
        except (urllib.error.URLError, OSError) as exc:
            raise _classify(exc) from None
        except http.client.HTTPException:
            raise ProviderError("host_unreachable", "connection closed before the end") from None

        size = part.stat().st_size if part.exists() else 0
        digest = sha256_file(part) if part.exists() else ""
        if size > max_size or (sha256 is not None and digest != sha256):
            discard_partial(dest)
            raise ProviderError("check_failed", f"size {size}, sha256 {digest[:12]}…")
        dest.unlink(missing_ok=True)
        part.replace(dest)
        record.unlink(missing_ok=True)
        return FetchResult(dest, size, digest, resumed)

    @staticmethod
    def _resumable_bytes(part: Path, record: Path, sha256: str | None, max_size: int) -> int:
        """Bytes of a matching partial download, else 0 (and stale files removed)."""
        if not part.exists():
            record.unlink(missing_ok=True)
            return 0
        try:
            meta = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        if not isinstance(meta, dict) or meta.get("sha256") != sha256 or meta.get("max_size") != max_size:
            part.unlink(missing_ok=True)
            return 0
        size = part.stat().st_size
        return size if size <= max_size else 0


def _total_from_content_range(value: str | None) -> int | None:
    # "bytes 100-999/1000"
    if not value or "/" not in value:
        return None
    total = value.rsplit("/", 1)[1].strip()
    return int(total) if total.isdigit() else None
