# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A minimal WebSocket server side (RFC 6455) over the standard HTTP server's connection.

Only what the local pages need: text messages both ways, ping and pong, close; client frames must be
masked; binary messages, extensions and messages over ``max_message`` bytes close the connection.
Sending is thread-safe; receiving belongs to the connection's own thread.
"""

import base64
import hashlib
import socket
import struct
import threading
from typing import BinaryIO

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
CLOSE_NORMAL, CLOSE_PROTOCOL, CLOSE_UNSUPPORTED, CLOSE_TOO_BIG = 1000, 1002, 1003, 1009


def accept_key(key: str) -> str:
    """``Sec-WebSocket-Accept`` for a client's ``Sec-WebSocket-Key``."""
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


def valid_key(key: str) -> bool:
    try:
        return len(base64.b64decode(key, validate=True)) == 16
    except (ValueError, TypeError):
        return False


class ConnectionClosed(Exception):
    pass


SEND_TIMEOUT_S = 5.0
"""A write to a page that stopped reading (a frozen background tab) fails after this long."""


def limit_send_time(sock: socket.socket, seconds: float = SEND_TIMEOUT_S) -> None:
    """A send timeout that leaves receiving unlimited (a page may stay open for days without sending)."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, int(seconds * 1000))  # Windows: a DWORD of ms
    except OSError:
        pass


class WebSocket:
    def __init__(self, rfile: BinaryIO, wfile: BinaryIO, max_message: int = 64 * 1024,
                 sock: socket.socket | None = None) -> None:  # fmt: skip
        self._rfile = rfile
        self._wfile = wfile
        self._max = max_message
        self._sock = sock
        self._send_lock = threading.Lock()
        self.closed = False
        self.browser = ""
        """The page's browser family, for the log."""

    def abort(self) -> None:
        """End the connection at once, without the send lock: a blocked write fails, and the reading
        thread gets the end of the stream."""
        self.closed = True
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # --- receiving (the connection's thread) -----------------------------------------------------

    def receive(self) -> str | None:
        """The next text message; None once the connection is closed (by either side)."""
        parts: list[bytes] = []
        size = 0
        while not self.closed:
            try:
                fin, opcode, payload = self._read_frame()
            except (ConnectionClosed, OSError):
                self.closed = True
                return None
            except _ProtocolError as exc:
                self.close(exc.code)
                return None
            if opcode == OP_PING:
                self._send_frame(OP_PONG, payload)
            elif opcode == OP_PONG:
                continue
            elif opcode == OP_CLOSE:
                self.close(CLOSE_NORMAL)
                return None
            elif opcode == OP_BINARY or (opcode == OP_CONT and not parts) or (opcode == OP_TEXT and parts):
                self.close(CLOSE_UNSUPPORTED if opcode == OP_BINARY else CLOSE_PROTOCOL)
                return None
            else:
                size += len(payload)
                if size > self._max:
                    self.close(CLOSE_TOO_BIG)
                    return None
                parts.append(payload)
                if fin:
                    try:
                        return b"".join(parts).decode("utf-8")
                    except UnicodeDecodeError:
                        self.close(CLOSE_PROTOCOL)
                        return None
        return None

    def _read_exact(self, n: int) -> bytes:
        data = self._rfile.read(n)
        if data is None or len(data) < n:
            raise ConnectionClosed
        return data

    def _read_frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = self._read_exact(2)
        if b0 & 0x70:
            raise _ProtocolError(CLOSE_PROTOCOL)  # no extension was agreed
        fin, opcode = bool(b0 & 0x80), b0 & 0x0F
        if not b1 & 0x80:
            raise _ProtocolError(CLOSE_PROTOCOL)  # client frames are masked
        length = b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack("!H", self._read_exact(2))
        elif length == 127:
            (length,) = struct.unpack("!Q", self._read_exact(8))
        if opcode >= 0x8 and (length > 125 or not fin):
            raise _ProtocolError(CLOSE_PROTOCOL)
        if opcode not in (OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG):
            raise _ProtocolError(CLOSE_PROTOCOL)
        if length > self._max:
            raise _ProtocolError(CLOSE_TOO_BIG)
        mask = self._read_exact(4)
        data = bytearray(self._read_exact(length))
        for i in range(length):
            data[i] ^= mask[i & 3]
        return fin, opcode, bytes(data)

    # --- sending (any thread) --------------------------------------------------------------------

    def send(self, text: str) -> bool:
        """False if the connection is closed or the write failed."""
        return self._send_frame(OP_TEXT, text.encode("utf-8"))

    def close(self, code: int = CLOSE_NORMAL) -> None:
        if self.closed:
            return
        if self._send_lock.acquire(timeout=1.0):
            self._send_lock.release()
            self._send_frame(OP_CLOSE, struct.pack("!H", code))
            self.closed = True
        else:  # a write is stuck on a page that stopped reading
            self.abort()

    def _send_frame(self, opcode: int, payload: bytes) -> bool:
        n = len(payload)
        if n < 126:
            header = struct.pack("!BB", 0x80 | opcode, n)
        elif n < 1 << 16:
            header = struct.pack("!BBH", 0x80 | opcode, 126, n)
        else:
            header = struct.pack("!BBQ", 0x80 | opcode, 127, n)
        with self._send_lock:
            if self.closed:
                return False
            try:
                self._wfile.write(header + payload)
                self._wfile.flush()
                return True
            except OSError:
                self.closed = True
                return False


class _ProtocolError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code
