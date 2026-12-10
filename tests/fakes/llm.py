# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test LLM providers.

- ``FakeLlmProvider``: an ``LlmProvider`` in memory. It records every chat request with the system
  prompt it got (and the request text LM Studio would get), and streams scripted answers.
- ``FakeLmStudio``: a local HTTP server that answers like LM Studio's ``/api/v1/*`` (model list,
  load, streaming chat as server-sent events in chunked transfer encoding, download), so the
  ``lmstudio`` provider is tested without LM Studio or network (NFR-9).
"""

import http.server
import json
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.llm import LlmDelta, LlmModel, LlmRequest, LlmStatus
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.llm.prompt import final_message, format_input

WAIT_FOR_CANCEL = object()
"""A piece of a scripted answer: the stream blocks there until it is cancelled (at most 10 s)."""

FAKE_DESCRIPTOR = ProviderDescriptor(
    id="fake_llm",
    kind="llm",
    api=API_VERSIONS["llm"],
    title="Test LLM",
    capabilities=("list_models", "load_model", "stream"),
    settings=(SettingSpec(id="context_length", kind="number", title="Context length", default=8192),),
)

ONLINE_DESCRIPTOR = ProviderDescriptor(
    id="fake_online_llm",
    kind="llm",
    api=API_VERSIONS["llm"],
    title="Test online LLM",
    locality="online",
    capabilities=("stream",),
    settings=(
        SettingSpec(id="address", kind="string", default="https://llm.example"),
        SettingSpec(id="key", kind="secret", optional=True),
    ),
)


@dataclass(frozen=True)
class ChatRecord:
    """One chat request as the provider received it."""

    req: LlmRequest
    system: str
    input: str  # the request text as LM Studio would get it in its field "input"


class FakeLlmProvider:
    """Scripted ``LlmProvider``. Answers are lists of pieces: text, ``LlmDelta``, an exception to
    raise, or ``WAIT_FOR_CANCEL``. Without a scripted answer it answers ``default_answer``."""

    descriptor = FAKE_DESCRIPTOR

    def __init__(
        self,
        *answers: list[Any],
        model_ids: tuple[str, ...] = ("test-model",),
        context_length: int = 8192,
        state: str = "available",
    ) -> None:
        self.answers: deque[list[Any]] = deque(answers)
        self.default_answer: list[Any] = ["<en>OK</en>"]
        self.model_ids = model_ids
        self.context_length = context_length
        self.state = state
        self.loaded: str | None = None
        self.loaded_context: int | None = None
        self.requests: list[ChatRecord] = []
        self.ready_calls: list[str] = []
        self.status_calls = 0
        self.fail_ready: BaseException | None = None
        self.fail_status: BaseException | None = None
        self.ready_delay = 0.0
        self.delay = 0.0
        self.started = threading.Event()
        self.finished = threading.Event()
        self.cancel_seen = threading.Event()
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def say(self, *pieces: Any) -> None:
        """Script the next answer."""
        self.answers.append(list(pieces))

    def unload(self) -> None:
        """The model was unloaded outside the app (LM Studio's own UI, out of memory)."""
        self.loaded = None

    # --- LlmProvider ----------------------------------------------------------------------------

    def status(self) -> LlmStatus:
        self.status_calls += 1
        if self.fail_status is not None:
            raise self.fail_status
        return LlmStatus(self.state, self.loaded if self.state == "available" else None)  # type: ignore[arg-type]

    def models(self) -> list[LlmModel]:
        return [LlmModel(m, m.title(), 32768, m == self.loaded) for m in self.model_ids]

    def ensure_ready(self, model_id: str) -> None:
        self.ready_calls.append(model_id)
        if self.ready_delay:
            time.sleep(self.ready_delay)
        if self.fail_ready is not None:
            raise self.fail_ready
        self.loaded = model_id
        self.loaded_context = self.context_length

    def loaded_context_length(self, model_id: str) -> int | None:
        return self.loaded_context if self.loaded == model_id else None

    def chat(self, req: LlmRequest, system: str, cancel: CancelToken) -> Iterator[LlmDelta]:
        self.requests.append(ChatRecord(req, system, format_input(req.history, final_message(req))))
        script = self.answers.popleft() if self.answers else list(self.default_answer)
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            for piece in script:
                if cancel.cancelled:
                    self.cancel_seen.set()
                    return
                if piece is WAIT_FOR_CANCEL:
                    if cancel.wait(10):
                        self.cancel_seen.set()
                    return
                if isinstance(piece, BaseException):
                    raise piece
                yield piece if isinstance(piece, LlmDelta) else LlmDelta(str(piece))
                if self.delay and cancel.wait(self.delay):
                    self.cancel_seen.set()
                    return
        finally:
            with self._lock:
                self.active -= 1
            self.finished.set()


# --- a local LM Studio --------------------------------------------------------------------------


def lm_model(key: str, *, type: str = "llm", max_context: int = 32768, loaded: int | None = None,
             reasoning: tuple[str, ...] = (), reasoning_default: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A model entry of ``GET /api/v1/models`` in the shape LM Studio returns."""
    item: dict[str, Any] = {
        "type": type,
        "publisher": "test",
        "key": key,
        "display_name": key.title(),
        "quantization": {"name": "Q4_K_M", "bits_per_weight": 4},
        "size_bytes": 1000,
        "params_string": "1B",
        "loaded_instances": [] if loaded is None else [{"id": key, "config": {"context_length": loaded}}],
        "max_context_length": max_context,
        "format": "gguf",
    }
    if type == "llm":
        item["capabilities"] = {"vision": False, "trained_for_tool_use": False}
        if reasoning:
            item["capabilities"]["reasoning"] = {"allowed_options": list(reasoning), "default": reasoning_default or reasoning[0]}
        item["description"] = None
    return item


@dataclass
class LmStudioState:
    models: list[dict[str, Any]] = field(default_factory=lambda: [lm_model("test-model"), lm_model("embed", type="embedding")])
    answers: deque[list[str]] = field(default_factory=deque)
    default_answer: list[str] = field(default_factory=lambda: ["<en>OK</en>"])
    requests: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = field(default_factory=list)
    token: str | None = None  # required bearer token
    delay: float = 0.0  # seconds between message deltas
    stall: float = 0.0  # seconds before the first event of a streamed chat
    fail_chat: int | None = None  # HTTP status for the next streamed chat
    error_event: bool = False  # an error event before chat.end
    cut: bool = False  # close the stream before chat.end
    plain_json: bool = False  # answer a streamed chat with one JSON body
    write_failed: threading.Event = field(default_factory=threading.Event)

    def say(self, *pieces: str) -> None:
        self.answers.append(list(pieces))

    def chats(self, stream_only: bool = True) -> list[dict[str, Any]]:
        """Bodies of the chat requests received; by default only streamed (not the warm-up)."""
        return [b for m, p, b, _ in self.requests if p == "/api/v1/chat" and b is not None and (b.get("stream") or not stream_only)]

    def paths(self) -> list[tuple[str, str]]:
        return [(m, p) for m, p, _, _ in self.requests]


class _LmHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: LmStudioState

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET", None)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        self._handle("POST", json.loads(raw.decode("utf-8")) if raw else None)

    def _handle(self, method: str, body: dict[str, Any] | None) -> None:
        state = self.state
        path = self.path.split("?")[0]
        state.requests.append((method, path, body, dict(self.headers)))
        if state.token is not None and self.headers.get("Authorization") != f"Bearer {state.token}":
            self._json(401, {"error": {"type": "invalid_request", "message": "token"}})
            return
        if method == "GET" and path == "/api/v1/models":
            self._json(200, {"models": state.models})
        elif method == "POST" and path == "/api/v1/models/load":
            self._load(body or {})
        elif method == "POST" and path == "/api/v1/chat":
            self._chat(body or {})
        elif method == "POST" and path == "/api/v1/models/download":
            self._json(200, {"job_id": "job_1", "status": "downloading", "total_size_bytes": 2000, "started_at": "2026-12-10T10:00:00Z"})
        elif method == "GET" and path.startswith("/api/v1/models/download/status/"):
            job = path.rsplit("/", 1)[-1]
            if job != "job_1":
                self._json(404, {"error": {"type": "job_not_found", "message": "no such job"}})
            else:
                self._json(200, {"job_id": job, "status": "downloading", "total_size_bytes": 2000, "downloaded_bytes": 500})
        else:
            self._json(404, {"error": f"Unexpected endpoint or method. ({method} {path})"})

    def _load(self, body: dict[str, Any]) -> None:
        for model in self.state.models:
            if model["key"] == body.get("model"):
                context = int(body.get("context_length") or 4096)
                model["loaded_instances"] = [{"id": model["key"], "config": {"context_length": context}}]
                self._json(200, {"type": "llm", "instance_id": model["key"], "load_time_seconds": 0.1, "status": "loaded",
                                 "load_config": {"context_length": context}})  # fmt: skip
                return
        self._json(404, {"error": {"type": "model_not_found", "message": "no such model"}})

    def _chat(self, body: dict[str, Any]) -> None:
        state = self.state
        if not body.get("stream"):  # the warm-up
            self._json(200, _result(body.get("model"), "Hello"))
            return
        if state.fail_chat is not None:
            status, state.fail_chat = state.fail_chat, None
            self._json(status, {"error": {"type": "internal_error", "message": "failed"}})
            return
        pieces = state.answers.popleft() if state.answers else list(state.default_answer)
        if state.plain_json:
            self._json(200, _result(body.get("model"), "".join(pieces)))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            if state.stall:
                time.sleep(state.stall)
            self._event("chat.start", {"model_instance_id": body.get("model")})
            self._event("prompt_processing.start", {})
            self._event("prompt_processing.end", {})
            self._event("message.start", {})
            for piece in pieces:
                self._event("message.delta", {"content": piece})
                if state.delay:
                    time.sleep(state.delay)
            self._event("message.end", {})
            if state.error_event:
                self._event("error", {"error": {"type": "internal_error", "message": "model crashed"}})
            if state.cut:
                self.wfile.write(b"0\r\n\r\n")
                return
            self._event("chat.end", {"result": _result(body.get("model"), "".join(pieces))})
            self.wfile.write(b"0\r\n\r\n")
        except (ConnectionError, OSError):
            state.write_failed.set()

    def _event(self, kind: str, payload: dict[str, Any]) -> None:
        data = {"type": kind, **payload}
        chunk = f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()

    def _json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(raw)


def _result(model: Any, text: str) -> dict[str, Any]:
    return {
        "model_instance_id": model,
        "output": [{"type": "message", "content": text}],
        "stats": {"input_tokens": 10, "total_output_tokens": 5, "reasoning_output_tokens": 0,
                  "tokens_per_second": 50.0, "time_to_first_token_seconds": 0.05},
    }  # fmt: skip


class FakeLmStudio:
    """A running local LM Studio stand-in; ``base`` is its address. Use as a context manager."""

    def __init__(self) -> None:
        self.state = LmStudioState()
        handler = type("Handler", (_LmHandler,), {"state": self.state})
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> "FakeLmStudio":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
