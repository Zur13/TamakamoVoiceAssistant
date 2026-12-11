# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The local HTTP server of the pages (D5, SEC-4, architecture 5.5 and 8).

- Bound to 127.0.0.1 only, the default port or the next free one; the socket is exclusive, so no other
  program can bind the same port.
- Every request: ``Host`` must name this server (against DNS rebinding) and ``Origin``, when sent, must
  be this server's origin; no cross-origin headers are ever sent.
- ``/api/*`` (except the interface strings): the session token in the ``X-Tamakamo-Token`` header. ``/ws``: the token as the WebSocket
  subprotocol ``token.<token>`` next to ``tamakamo`` (a browser cannot set headers there). The pages
  read the token from the URL fragment, which never reaches the server or a ``Referer``.
- Static pages carry no data and need no token; a strict Content Security Policy forbids inline script
  and foreign sources, and every text is inserted by the pages as text, never as HTML.
"""

import hmac
import json
import logging
import re
import secrets
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from tamakamo.ui.websocket import WebSocket, accept_key, limit_send_time, valid_key

log = logging.getLogger(__name__)

DEFAULT_PORT = 47391
PORTS_TO_TRY = 20
STATIC_DIR = Path(__file__).with_name("static")
MAX_BODY = 2 * 1024 * 1024
"""Room for a short user WAV sent as base64 (the Responses and cues page)."""
DRAIN_LIMIT = 1024 * 1024  # a refused body is still read (up to this), or Windows resets the connection
TOKEN_HEADER = "X-Tamakamo-Token"
CONFIRM_HEADER = "X-Tamakamo-Confirm"
PAGES = {"/": "index.html", "/settings": "settings.html", "/wizard": "settings.html"}
PUBLIC_API = {("GET", "/api/locales")}
"""Interface strings only: a page opened without the token can still say, in the interface language,
where to open it from."""
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                ".png": "image/png"}  # fmt: skip
_STATIC_NAME = re.compile(r"^/static/([a-z0-9_-]+\.(?:js|css|svg|png))$")


@dataclass
class ApiRequest:
    method: str
    path: str
    query: dict[str, str]
    params: dict[str, str]
    body: Any
    confirm: str | None = None


@dataclass
class ApiResponse:
    status: int = 200
    body: Any = None
    text: str | None = None
    filename: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    data: bytes | None = None
    content_type: str = "application/octet-stream"


Handler = Callable[[ApiRequest], ApiResponse]
Route = tuple[str, str, Handler]
"""(method, path pattern with ``{name}`` segments, handler)."""


class Router:
    def __init__(self, routes: list[Route]) -> None:
        self._routes = [(m, re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[A-Za-z0-9_.-]+)", p) + "$"), h)
                        for m, p, h in routes]  # fmt: skip

    def find(self, method: str, path: str) -> tuple[Handler | None, dict[str, str], bool]:
        """(handler, params, path known with another method)."""
        known = False
        for m, pattern, handler in self._routes:
            match = pattern.match(path)
            if match:
                if m == method:
                    return handler, match.groupdict(), True
                known = True
        return None, {}, known


class UiServer:
    """``serve_socket(ws)`` runs on the connection's thread for each accepted WebSocket."""

    def __init__(
        self,
        routes: list[Route],
        serve_socket: Callable[[WebSocket], None],
        *,
        port: int = DEFAULT_PORT,
        ports_to_try: int = PORTS_TO_TRY,
        token: str | None = None,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        self.token = token or secrets.token_urlsafe(32)
        self._router = Router(routes)
        self._serve_socket = serve_socket
        self._first_port = port
        self._tries = max(1, ports_to_try) if port else 1
        self._static_dir = static_dir
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    def start(self) -> None:
        handler = type("_BoundHandler", (_Handler,), {"ui": self})
        error: OSError | None = None
        for offset in range(self._tries):
            port = self._first_port + offset if self._first_port else 0
            try:
                self._server = _Server(("127.0.0.1", port), handler)
                break
            except OSError as exc:
                error = exc
        if self._server is None:
            raise error or OSError("no free port")
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="ui-server", daemon=True)
        self._thread.start()
        log.info("pages served on port %d", self.port)

    def url(self, path: str = "/") -> str:
        """The address with the session token in the fragment (section 6.12)."""
        return f"http://127.0.0.1:{self.port}{path}#token={self.token}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # --- checks used by the handler ----------------------------------------------------------------

    def host_ok(self, host: str | None) -> bool:
        return (host or "").lower() in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")

    def origin_ok(self, origin: str | None, required: bool) -> bool:
        if origin is None:
            return not required
        return origin.lower() in (f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}")

    def token_ok(self, value: str | None) -> bool:
        return value is not None and hmac.compare_digest(value.encode("utf-8"), self.token.encode("utf-8"))


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False  # stopping never waits for a page's open connection
    allow_reuse_address = False  # on Windows it would let another program bind the same port

    def server_bind(self) -> None:
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive is not None:
            self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        super().server_bind()


class _Handler(BaseHTTPRequestHandler):
    ui: UiServer
    server_version = "Tamakamo"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - base class signature
        pass  # request lines may carry history ids and search text; nothing is logged

    # --- entry points ------------------------------------------------------------------------------

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        path = url.path
        if not self.ui.host_ok(self.headers.get("Host")):
            return self._refuse(HTTPStatus.FORBIDDEN, "host")
        unsafe = method != "GET"
        if not self.ui.origin_ok(self.headers.get("Origin"), required=False):
            return self._refuse(HTTPStatus.FORBIDDEN, "origin")
        if method == "GET" and path == "/ws":
            return self._websocket()
        if method == "GET" and (path in PAGES or path.startswith("/static/")):
            return self._static(path)
        if not path.startswith("/api/"):
            return self._refuse(HTTPStatus.NOT_FOUND, "not_found")
        if (method, path) not in PUBLIC_API and not self.ui.token_ok(self.headers.get(TOKEN_HEADER)):
            return self._refuse(HTTPStatus.FORBIDDEN, "token")
        if unsafe and (self.headers.get("Content-Type") or "").split(";")[0].strip() not in ("", "application/json"):
            return self._refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "content_type")
        handler, params, known = self.ui._router.find(method, path)
        if handler is None:
            return self._refuse(HTTPStatus.METHOD_NOT_ALLOWED if known else HTTPStatus.NOT_FOUND, "no_route")
        body = self._read_json()
        if body is _BAD_BODY:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_body"})
        request = ApiRequest(method, path, dict(parse_qsl(url.query)), params, body, self.headers.get(CONFIRM_HEADER))
        try:
            response = handler(request)
        except Exception:  # noqa: BLE001 - a failing handler answers 500, never stops the server
            log.exception("page request failed: %s %s", method, re.sub(r"/[^/]{12,}", "/…", path))
            return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal"})
        if response.text is not None or response.data is not None:
            return self._send_text(response)
        return self._send_json(response.status, response.body if response.body is not None else {}, response.headers)

    # --- pieces ------------------------------------------------------------------------------------

    def _read_json(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return _BAD_BODY
        if length <= 0:
            return None
        if length > MAX_BODY:
            self._drain(length)
            return _BAD_BODY
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _BAD_BODY

    def _drain(self, length: int) -> None:
        remaining = min(length, DRAIN_LIMIT)
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _refuse(self, status: HTTPStatus, reason: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > 0:
            self._drain(length)
        self.close_connection = True  # a refused client gets no second request on this connection
        self._send_json(status, {"error": reason}, {"Connection": "close"})

    def _common_headers(self) -> None:
        port = self.ui.port
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            f"connect-src 'self' ws://127.0.0.1:{port} ws://localhost:{port}; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )

    def _send_json(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self._common_headers()
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, response: ApiResponse) -> None:
        """A file for the page to save: plain text, or ``data`` with its content type."""
        if response.data is not None:
            data, content_type = response.data, response.content_type
        else:
            data, content_type = (response.text or "").encode("utf-8"), "text/plain; charset=utf-8"
        self.send_response(response.status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if response.filename:
            self.send_header("Content-Disposition", f'attachment; filename="{response.filename}"')
        self._common_headers()
        self.end_headers()
        self.wfile.write(data)

    def _static(self, path: str) -> None:
        if path in PAGES:
            name, content_type = PAGES[path], "text/html; charset=utf-8"
        else:
            match = _STATIC_NAME.match(path)
            if not match:
                return self._refuse(HTTPStatus.NOT_FOUND, "not_found")
            name = match.group(1)
            content_type = STATIC_TYPES[Path(name).suffix]
        file = self.ui._static_dir / name
        if not file.is_file():
            return self._refuse(HTTPStatus.NOT_FOUND, "not_found")
        data = file.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._common_headers()
        self.end_headers()
        self.wfile.write(data)

    def _websocket(self) -> None:
        headers = self.headers
        upgrade = (headers.get("Upgrade") or "").lower() == "websocket"
        connection = "upgrade" in (headers.get("Connection") or "").lower()
        key = headers.get("Sec-WebSocket-Key") or ""
        protocols = [p.strip() for p in (headers.get("Sec-WebSocket-Protocol") or "").split(",")]
        token = next((p[len("token.") :] for p in protocols if p.startswith("token.")), None)
        if not (upgrade and connection and valid_key(key) and headers.get("Sec-WebSocket-Version") == "13"):
            return self._refuse(HTTPStatus.BAD_REQUEST, "not_websocket")
        if not self.ui.origin_ok(headers.get("Origin"), required=True):
            return self._refuse(HTTPStatus.FORBIDDEN, "origin")
        if "tamakamo" not in protocols or not self.ui.token_ok(token):
            return self._refuse(HTTPStatus.FORBIDDEN, "token")
        self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.send_header("Sec-WebSocket-Protocol", "tamakamo")
        self.end_headers()
        self.wfile.flush()
        self.connection.settimeout(None)  # the page may stay open for days
        limit_send_time(self.connection)  # but a page that stops reading cannot hold a write
        self.close_connection = True
        ws = WebSocket(self.rfile, self.wfile, sock=self.connection)
        ws.browser = _browser(headers.get("User-Agent") or "")  # the family only, for the log
        try:
            self.ui._serve_socket(ws)
        finally:
            ws.close()


def _browser(agent: str) -> str:
    """The browser family of a User-Agent, for the log; nothing else of the header is kept."""
    for name in ("Firefox", "Edg", "OPR", "Chrome", "Safari"):
        if name in agent:
            return {"Edg": "Edge", "OPR": "Opera"}.get(name, name)
    return "other"


_BAD_BODY = object()
