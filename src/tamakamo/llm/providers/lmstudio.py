# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``lmstudio``: LM Studio's native REST API ``/api/v1/*`` (D20, A2, LLM-1 ... LLM-10).

Endpoints used:

- ``GET  /api/v1/models``: models with ``type``, ``key``, ``display_name``, ``max_context_length``,
  ``loaded_instances[{id, config{context_length}}]``, ``capabilities.reasoning{allowed_options,
  default}``; ``status`` and ``models`` (language models only, ``type: llm``).
- ``POST /api/v1/models/load``: ``{model, context_length, echo_load_config}``, explicit context length
  and no time-to-live (LLM-5); followed by a one-token warm-up chat.
- ``POST /api/v1/chat``: ``{model, system_prompt, input, stream: true, store: false, reasoning,
  max_output_tokens}``. The endpoint takes no roles, so the history goes as text into ``input``
  (``tamakamo.llm.prompt.format_input``). ``store`` is always false and ``previous_response_id`` is
  never sent (SEC-3). The answer streams as server-sent events: ``message.delta {content}`` carries
  text, ``error {error{type, code}}`` does not end the stream, ``chat.end`` does.
- ``POST /api/v1/models/download``, ``GET /api/v1/models/download/status/{job_id}`` (LLM-9).

Reasoning (LLM-6): off unless the setting is on. The field is sent only to models that declare
``capabilities.reasoning`` (LM Studio refuses a value a model does not support); a model whose options
lack ``off`` gets its lowest level and ``reasoning_warning`` is true, for the LLM page.

The model of ``chat`` is the one of the latest ``ensure_ready`` (the port's ``chat`` has no model
argument). HTTP goes through ``urllib`` without any proxy: the server is normally this computer. A
non-local address is allowed but must be confirmed by the user first (LLM-1): ``is_local_address``
answers that before the setting is saved, ``LmStudioProvider.is_local`` afterwards.

Cancellation shuts the socket of the running chat down, which ends a blocked read at once. Failures
raise ``ProviderError`` with an LLM error code; the service turns them into ``LlmDelta(error=...)``.
No request or answer text goes into errors or the log.
"""

import functools
import http.client
import ipaddress
import json
import logging
import os
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from tamakamo.contracts.common import CancelToken
from tamakamo.contracts.descriptors import ProviderDescriptor, SettingSpec
from tamakamo.contracts.errors import ProviderError
from tamakamo.contracts.llm import LlmDelta, LlmModel, LlmRequest, LlmStatus
from tamakamo.contracts.platform import CredentialStore
from tamakamo.llm.prompt import final_message, format_input

log = logging.getLogger(__name__)

DEFAULT_ADDRESS = "http://127.0.0.1:1234"
DEFAULT_CONTEXT_LENGTH = 8192

DESCRIPTOR = ProviderDescriptor(
    id="lmstudio",
    kind="llm",
    api=1,
    title="LM Studio",
    locality="local",
    capabilities=("list_models", "load_model", "download_model", "stream", "reasoning_off"),
    settings=(
        SettingSpec(id="address", kind="string", title="Server address", default=DEFAULT_ADDRESS),
        SettingSpec(id="token", kind="secret", title="Access token", optional=True),
        SettingSpec(
            id="context_length", kind="number", title="Context length at model load", default=DEFAULT_CONTEXT_LENGTH
        ),
        SettingSpec(id="reasoning", kind="flag", title="Reasoning", default=False),
    ),
    requires_components=(),
)

STATUS_TIMEOUT = 3.0
"""Seconds for the model list (status, models, the check before a request)."""
LOAD_TIMEOUT = 600.0
"""Seconds a model load may take; LM Studio answers when the model is loaded."""
CHAT_TIMEOUT = 60.0
"""Longest silence of a chat stream (before the first event and between events): ``llm_timeout``."""
WARMUP_INPUT = "Hi"

_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain"})


def is_local_address(address: str) -> bool:
    """True if the address points to this computer (LLM-1): ``localhost`` or a loopback IP."""
    try:
        host = urlsplit(address.strip()).hostname or ""
    except ValueError:
        return False
    host = host.lower().rstrip(".")
    if host in _LOCAL_NAMES or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def lmstudio_installed(env: Mapping[str, str] | None = None) -> bool:
    """Whether LM Studio seems installed for this user (LLM-2 "not found"): its data folder
    ``%USERPROFILE%\\.lmstudio`` or its program folder exists."""
    env = os.environ if env is None else env
    candidates: list[Path] = []
    if env.get("USERPROFILE"):
        candidates.append(Path(env["USERPROFILE"]) / ".lmstudio")
    if env.get("LOCALAPPDATA"):
        candidates.append(Path(env["LOCALAPPDATA"]) / "Programs" / "LM Studio")
    for var in ("PROGRAMFILES", "ProgramW6432"):
        if env.get(var):
            candidates.append(Path(env[var]) / "LM Studio")
    return any(path.exists() for path in candidates)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One model of the list, with what the LLM page shows (LLM-3)."""

    key: str
    title: str
    type: str
    max_context_length: int
    loaded_contexts: tuple[int, ...]  # context length of each loaded instance
    reasoning_options: tuple[str, ...]
    reasoning_default: str | None
    size_bytes: int | None
    quantization: str | None
    params: str | None

    @property
    def loaded(self) -> bool:
        return bool(self.loaded_contexts)

    @property
    def reasoning_capable(self) -> bool:
        return bool(self.reasoning_options)


@dataclass(frozen=True, slots=True)
class DownloadState:
    """A model download in LM Studio (LLM-9); ``status``: downloading, paused, completed, failed,
    already_downloaded."""

    status: str
    job_id: str | None = None
    total_size_bytes: int | None = None
    downloaded_bytes: int | None = None


class _Unreachable(ProviderError):
    """The server did not accept the connection (not running, wrong address)."""

    def __init__(self, message: str = "") -> None:
        super().__init__("llm_unavailable", message)


# --- HTTP with a socket the cancel token can shut down ----------------------------------------------


class _Socket:
    """Holds the socket of one request so that another thread can shut it down."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self.aborted = False

    def attach(self, sock: socket.socket | None) -> None:
        with self._lock:
            self._sock = sock
            aborted = self.aborted
        if aborted:
            self._shutdown(sock)

    def abort(self) -> None:
        with self._lock:
            self.aborted = True
            sock = self._sock
        self._shutdown(sock)

    @staticmethod
    def _shutdown(sock: socket.socket | None) -> None:
        """Shut the socket down and close its handle. On Windows only closing the handle wakes a read
        blocked in another thread; ``detach`` first leaves the Python object without a handle, so
        that thread fails cleanly instead of touching a handle the system may hand out again."""
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            handle = sock.detach()
        except OSError:
            return
        if handle != -1:
            try:
                socket.close(handle)
            except OSError:
                pass


def _capturing(base: type[http.client.HTTPConnection], holder: _Socket) -> Callable[..., http.client.HTTPConnection]:
    class Connection(base):  # type: ignore[valid-type, misc]
        def connect(self) -> None:
            super().connect()
            holder.attach(self.sock)

    return Connection


class _HttpHandler(urllib.request.HTTPHandler):
    def __init__(self, holder: _Socket) -> None:
        super().__init__()
        self._holder = holder

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_capturing(http.client.HTTPConnection, self._holder), req)


class _HttpsHandler(urllib.request.HTTPSHandler):
    def __init__(self, holder: _Socket) -> None:
        super().__init__()
        self._holder = holder

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        connection = _capturing(http.client.HTTPSConnection, self._holder)
        return self.do_open(connection, req, context=self._context)  # type: ignore[attr-defined]


def _error_kind(exc: urllib.error.HTTPError) -> str:
    """The ``error.type`` of an LM Studio error body (or "-"); never its message."""
    try:
        body = json.loads(exc.read().decode("utf-8", "replace") or "{}")
    except (ValueError, OSError):
        return "-"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("type") or error.get("code") or "-")
    return "-"


# --- provider -----------------------------------------------------------------------------------


class LmStudioProvider:
    """``LlmProvider`` for LM Studio. Thread-safe; one chat at a time is the service's rule."""

    descriptor = DESCRIPTOR

    def __init__(
        self,
        settings: Mapping[str, Any],
        *,
        credentials: CredentialStore | None = None,
        installed: Callable[[], bool] = lmstudio_installed,
        chat_timeout: float = CHAT_TIMEOUT,
        status_timeout: float = STATUS_TIMEOUT,
        load_timeout: float = LOAD_TIMEOUT,
    ) -> None:
        address = str(settings.get("address") or DEFAULT_ADDRESS).strip().rstrip("/")
        if urlsplit(address).scheme not in ("http", "https") or not urlsplit(address).hostname:
            raise ProviderError("invalid_settings", "address must be an http or https URL")
        self.address = address
        self.context_length = int(settings.get("context_length") or DEFAULT_CONTEXT_LENGTH)
        self.reasoning = bool(settings.get("reasoning", False))
        self._token_ref = str(settings.get("token") or "")
        self._credentials = credentials
        self._installed = installed
        self._chat_timeout = chat_timeout
        self._status_timeout = status_timeout
        self._load_timeout = load_timeout
        self._lock = threading.Lock()
        self._catalog: dict[str, ModelInfo] = {}
        self._model: str | None = None

    # --- facts for the UI -----------------------------------------------------------------------

    @property
    def is_local(self) -> bool:
        """False: speech and answers leave this computer; the UI warns and asks first (LLM-1)."""
        return is_local_address(self.address)

    @property
    def model(self) -> str | None:
        """The model of the latest ``ensure_ready``, used by ``chat``."""
        with self._lock:
            return self._model

    def model_details(self) -> list[ModelInfo]:
        """Language models with size, quantisation, context length, loaded and reasoning (LLM-3)."""
        return [m for m in self._fetch_models().values() if m.type == "llm"]

    def loaded_context_length(self, model_id: str) -> int | None:
        """Context length of the loaded instance of ``model_id`` from the latest model list; None if
        not loaded or not known. No network."""
        with self._lock:
            info = self._catalog.get(model_id)
        return min(info.loaded_contexts) if info is not None and info.loaded_contexts else None

    def reasoning_warning(self, model_id: str) -> bool:
        """True if reasoning is off in the settings but the model cannot turn it off (LLM-6)."""
        with self._lock:
            info = self._catalog.get(model_id)
        if info is None or self.reasoning or not info.reasoning_capable:
            return False
        return "off" not in info.reasoning_options

    # --- port -----------------------------------------------------------------------------------

    def status(self) -> LlmStatus:
        """``not_found``: not installed (local address only); ``not_running``: no server answers;
        ``available``: the server answers (an HTTP error, a refused token included)."""
        try:
            catalog = self._fetch_models()
        except _Unreachable:
            local = self.is_local
            return LlmStatus("not_running" if not local or self._installed() else "not_found")
        except ProviderError as exc:
            if exc.code == "llm_timeout":
                return LlmStatus("not_running")
            return LlmStatus("available")
        with self._lock:
            current = self._model
        loaded = [m.key for m in catalog.values() if m.type == "llm" and m.loaded]
        model_loaded = current if current in loaded else (loaded[0] if loaded else None)
        return LlmStatus("available", model_loaded)

    def models(self) -> list[LlmModel]:
        """Language models only (no embedding models), each with its maximum context length."""
        return [LlmModel(m.key, m.title, m.max_context_length, m.loaded) for m in self.model_details()]

    def ensure_ready(self, model_id: str) -> None:
        """Load the model with the explicit context length of the settings, without a time-to-live,
        and warm it up (LLM-5). A model already loaded is used as it is."""
        with self._lock:
            self._model = model_id
        catalog = self._fetch_models()
        info = catalog.get(model_id)
        if info is None:
            raise ProviderError("llm_unavailable", "model not found")
        if info.type != "llm":
            raise ProviderError("llm_unavailable", "not a language model")
        if info.loaded:
            if min(info.loaded_contexts) < self.context_length:
                log.warning("lmstudio.loaded_with_smaller_context")
            return
        context = min(self.context_length, info.max_context_length) if info.max_context_length else self.context_length
        reply = self._json(
            "POST",
            "/api/v1/models/load",
            {"model": model_id, "context_length": context, "echo_load_config": True},
            self._load_timeout,
        )
        config = reply.get("load_config") if isinstance(reply, dict) else None
        loaded_context = config.get("context_length") if isinstance(config, dict) else None
        with self._lock:
            current = self._catalog.get(model_id, info)
            self._catalog[model_id] = _with_loaded(current, int(loaded_context or context))
        log.info("lmstudio.loaded context=%s", loaded_context or context)
        self._warm_up(model_id)

    def chat(self, req: LlmRequest, system: str, cancel: CancelToken) -> Iterator[LlmDelta]:
        """Stream the raw answer (tags included) as ``LlmDelta`` with ``language`` None."""
        model = self.model
        if not model:
            raise ProviderError("llm_unavailable", "no model; ensure_ready first")
        body: dict[str, Any] = {
            "model": model,
            "system_prompt": system,
            "input": format_input(req.history, final_message(req)),
            "stream": True,
            "store": False,
        }
        reasoning = self._reasoning_value(model)
        if reasoning is not None:
            body["reasoning"] = reasoning
        if req.max_tokens:
            body["max_output_tokens"] = int(req.max_tokens)
        holder = _Socket()
        cancel.on_cancel(holder.abort)
        if cancel.cancelled:
            return
        try:
            response = self._open("POST", "/api/v1/chat", body, self._chat_timeout, holder)
        except ProviderError:
            if cancel.cancelled:
                return
            raise
        try:
            yield from self._read_stream(response, cancel)
        finally:
            holder.abort()
            response.close()

    # --- optional capability download_model (LLM-9) ---------------------------------------------

    def download_model(self, model: str, quantization: str | None = None) -> DownloadState:
        """Ask LM Studio to download a model (a catalog id or a Hugging Face link)."""
        body: dict[str, Any] = {"model": model}
        if quantization:
            body["quantization"] = quantization
        return _download_state(self._json("POST", "/api/v1/models/download", body, self._status_timeout * 10))

    def download_status(self, job_id: str) -> DownloadState:
        path = "/api/v1/models/download/status/" + quote(job_id, safe="")
        return _download_state(self._json("GET", path, None, self._status_timeout))

    # --- internals ------------------------------------------------------------------------------

    def _token(self) -> str | None:
        if not self._token_ref or self._credentials is None:
            return None
        try:
            return self._credentials.get(self._token_ref)
        except Exception as exc:  # noqa: BLE001
            log.warning("lmstudio.token_unavailable %s", type(exc).__name__)
            return None

    def _open(
        self, method: str, path: str, body: Any, timeout: float, holder: _Socket | None = None
    ) -> http.client.HTTPResponse:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json, text/event-stream"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        token = self._token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(self.address + path, data=data, method=method, headers=headers)
        holder = holder or _Socket()
        no_proxy = urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(no_proxy, _HttpHandler(holder), _HttpsHandler(holder))
        try:
            return opener.open(request, timeout=timeout)  # type: ignore[no-any-return]
        except urllib.error.HTTPError as exc:
            kind = _error_kind(exc)
            exc.close()
            log.warning("lmstudio.http_error path=%s status=%s type=%s", path.split("/status/")[0], exc.code, kind)
            raise ProviderError("llm_unavailable", f"http {exc.code} {kind}") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderError("llm_timeout", "connect timeout") from None
            raise _Unreachable(type(exc.reason).__name__) from None
        except TimeoutError:
            raise ProviderError("llm_timeout", "timeout") from None
        except (OSError, http.client.HTTPException) as exc:
            raise _Unreachable(type(exc).__name__) from None

    def _json(self, method: str, path: str, body: Any, timeout: float) -> Any:
        response = self._open(method, path, body, timeout)
        try:
            raw = response.read()
        except TimeoutError:
            raise ProviderError("llm_timeout", "read timeout") from None
        except (OSError, http.client.HTTPException) as exc:
            raise _Unreachable(type(exc).__name__) from None
        finally:
            response.close()
        try:
            return json.loads(raw.decode("utf-8") or "null")
        except ValueError:
            raise ProviderError("llm_unavailable", "invalid JSON") from None

    def _fetch_models(self) -> dict[str, ModelInfo]:
        reply = self._json("GET", "/api/v1/models", None, self._status_timeout)
        items = reply.get("models") if isinstance(reply, dict) else None
        if not isinstance(items, list):
            raise ProviderError("llm_unavailable", "unexpected model list")
        catalog = {}
        for item in items:
            info = _model_info(item)
            if info is not None:
                catalog[info.key] = info
        with self._lock:
            self._catalog = catalog
        return catalog

    def _reasoning_value(self, model_id: str) -> str | None:
        with self._lock:
            info = self._catalog.get(model_id)
        if info is None or not info.reasoning_options:
            return None
        options = info.reasoning_options
        if self.reasoning:
            return "on" if "on" in options else info.reasoning_default
        if "off" in options:
            return "off"
        for level in ("low", "medium", "high"):
            if level in options:
                return level
        return None

    def _warm_up(self, model_id: str) -> None:
        body: dict[str, Any] = {
            "model": model_id,
            "input": WARMUP_INPUT,
            "max_output_tokens": 1,
            "store": False,
            "stream": False,
        }
        reasoning = self._reasoning_value(model_id)
        if reasoning is not None:
            body["reasoning"] = reasoning
        try:
            self._json("POST", "/api/v1/chat", body, self._load_timeout)
        except ProviderError as exc:
            log.warning("lmstudio.warm_up_failed code=%s", exc.code)

    def _read_stream(self, response: http.client.HTTPResponse, cancel: CancelToken) -> Iterator[LlmDelta]:
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type:
            yield from self._read_whole(response, cancel)
            return
        event: str | None = None
        data: list[str] = []
        ended = False
        failure: str | None = None
        while not ended:
            try:
                line = response.readline()
            except TimeoutError:
                if cancel.cancelled:
                    return
                raise ProviderError("llm_timeout", "no event in time") from None
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if cancel.cancelled:
                    return
                raise _Unreachable(type(exc).__name__) from None
            if cancel.cancelled:
                return
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            if text:
                if text.startswith(":"):
                    continue
                field, _, value = text.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if field == "event":
                    event = value
                elif field == "data":
                    data.append(value)
                continue
            if not data:
                event = None
                continue
            kind, payload = _event(event, data)
            event, data = None, []
            if kind == "message.delta":
                content = payload.get("content")
                if isinstance(content, str) and content:
                    yield LlmDelta(content)
            elif kind == "error":
                error = payload.get("error")
                failure = str(error.get("type") or "-") if isinstance(error, dict) else "-"
                log.warning("lmstudio.stream_error type=%s", failure)
            elif kind == "chat.end":
                ended = True
                _log_stats(payload.get("result"))
            elif kind == "model_load.start":
                log.info("lmstudio.model_loading_during_chat")
        if cancel.cancelled:
            return
        if failure is not None:
            raise ProviderError("llm_unavailable", f"stream error {failure}")
        if not ended:
            raise _Unreachable("stream ended before chat.end")

    def _read_whole(self, response: http.client.HTTPResponse, cancel: CancelToken) -> Iterator[LlmDelta]:
        """A server that answered without streaming: the whole ``/api/v1/chat`` result at once."""
        try:
            raw = response.read()
        except TimeoutError:
            if cancel.cancelled:
                return
            raise ProviderError("llm_timeout", "read timeout") from None
        except (OSError, http.client.HTTPException) as exc:
            if cancel.cancelled:
                return
            raise _Unreachable(type(exc).__name__) from None
        try:
            result = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise ProviderError("llm_unavailable", "invalid JSON") from None
        _log_stats(result)
        for item in result.get("output", []) if isinstance(result, dict) else []:
            if isinstance(item, dict) and item.get("type") == "message" and isinstance(item.get("content"), str):
                if item["content"]:
                    yield LlmDelta(item["content"])


def _event(event: str | None, data: list[str]) -> tuple[str, dict[str, Any]]:
    try:
        payload = json.loads("\n".join(data))
    except ValueError:
        return (event or "", {})
    if not isinstance(payload, dict):
        return (event or "", {})
    return (str(payload.get("type") or event or ""), payload)


def _log_stats(result: Any) -> None:
    stats = result.get("stats") if isinstance(result, dict) else None
    if isinstance(stats, dict):
        log.info(
            "lmstudio.stats input_tokens=%s output_tokens=%s reasoning_tokens=%s ttft=%s",
            stats.get("input_tokens"),
            stats.get("total_output_tokens"),
            stats.get("reasoning_output_tokens"),
            stats.get("time_to_first_token_seconds"),
        )


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _model_info(item: Any) -> ModelInfo | None:
    if not isinstance(item, dict) or not isinstance(item.get("key"), str):
        return None
    contexts: list[int] = []
    for instance in item.get("loaded_instances") or []:
        config = instance.get("config") if isinstance(instance, dict) else None
        context = _int(config.get("context_length")) if isinstance(config, dict) else None
        contexts.append(context or 0)
    capabilities = item.get("capabilities") if isinstance(item.get("capabilities"), dict) else {}
    reasoning = capabilities.get("reasoning") if isinstance(capabilities.get("reasoning"), dict) else {}
    options = tuple(str(o) for o in reasoning.get("allowed_options") or [] if isinstance(o, str))
    quantization = item.get("quantization")
    return ModelInfo(
        key=item["key"],
        title=str(item.get("display_name") or item["key"]),
        type=str(item.get("type") or ""),
        max_context_length=_int(item.get("max_context_length")) or 0,
        loaded_contexts=tuple(contexts),
        reasoning_options=options,
        reasoning_default=reasoning.get("default") if isinstance(reasoning.get("default"), str) else None,
        size_bytes=_int(item.get("size_bytes")),
        quantization=quantization.get("name") if isinstance(quantization, dict) else None,
        params=item.get("params_string") if isinstance(item.get("params_string"), str) else None,
    )


def _with_loaded(info: ModelInfo, context: int) -> ModelInfo:
    return replace(info, loaded_contexts=(context,))


def _download_state(reply: Any) -> DownloadState:
    if not isinstance(reply, dict):
        raise ProviderError("llm_unavailable", "unexpected download reply")
    return DownloadState(
        status=str(reply.get("status") or ""),
        job_id=reply.get("job_id") if isinstance(reply.get("job_id"), str) else None,
        total_size_bytes=_int(reply.get("total_size_bytes")),
        downloaded_bytes=_int(reply.get("downloaded_bytes")),
    )


def make_factory(credentials: CredentialStore | None = None) -> Callable[[Mapping[str, Any]], LmStudioProvider]:
    """The factory ``app`` registers: ``registry.register(DESCRIPTOR, make_factory(credentials))``.
    The ``token`` setting is a reference into the credential store (LLM-10), never the token."""
    return functools.partial(_create, credentials=credentials)


def _create(settings: Mapping[str, Any], *, credentials: CredentialStore | None) -> LmStudioProvider:
    return LmStudioProvider(settings, credentials=credentials)
