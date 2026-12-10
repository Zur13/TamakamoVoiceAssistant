# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ports provided by ``core``: event bus, settings, provider registry, consents, responses."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from tamakamo.contracts.descriptors import ProviderDescriptor
from tamakamo.contracts.events import Event
from tamakamo.contracts.version import ProviderKind

ALL_TOPICS = "*"
"""Topic key that subscribes a handler to every event (the log, the UI's event stream)."""


@dataclass(frozen=True, slots=True)
class Envelope:
    """An event as the bus delivers it: global sequence number and session time of publication."""

    seq: int
    t: float
    event: Event

    @property
    def topic(self) -> str:
        return self.event.topic


Handler = Callable[[Any], None]
"""Receives the event, or the ``Envelope`` for a subscription made with ``envelopes=True``."""


class Subscription(Protocol):
    name: str

    def cancel(self) -> None:
        """Stop delivery after the event being handled; events still queued are dropped."""
        ...


class EventBus(Protocol):
    """Publish-subscribe bus; delivery rules: ``docs/contracts/contracts.md``, "Event delivery"."""

    def publish(self, event: Event) -> None:
        """Queue ``event`` for every matching subscription. Thread-safe; never blocks on handlers."""
        ...

    def subscribe(
        self,
        name: str,
        handlers: Mapping[str, Handler],
        *,
        envelopes: bool = False,
    ) -> Subscription:
        """Subscribe ``handlers`` by topic (``ALL_TOPICS`` for every event) under one ordered mailbox.

        A module makes one subscription for all the topics it reads, so it sees them in publication
        order. ``name`` labels the delivery thread and log records.
        """
        ...


class Settings(Protocol):
    """Read access to the applied settings (``settings.yaml``, D6). Writes go through admin services."""

    @property
    def version(self) -> int:
        """Grows by one each time a valid file is applied."""
        ...

    def get(self, path: str, default: Any = None) -> Any:
        """Value at a dotted path, for example ``audio.output_device``; ``default`` if absent."""
        ...

    def snapshot(self) -> Mapping[str, Any]:
        """The whole applied settings tree, read-only."""
        ...


class ProviderRegistry(Protocol):
    """Providers by kind and id, registered by descriptor (ARC-13).

    ``create`` checks the descriptor's ``api`` against ``API_VERSIONS`` (``ContractVersionError``) and
    the online rules (``ConsentRequiredError``, ARC-10) before calling the provider's factory.
    """

    def descriptors(self, kind: ProviderKind) -> list[ProviderDescriptor]: ...

    def descriptor(self, kind: ProviderKind, provider_id: str) -> ProviderDescriptor | None: ...

    def create(self, kind: ProviderKind, provider_id: str, settings: Mapping[str, Any]) -> Any: ...


class ConsentStore(Protocol):
    """Consents to online providers (ARC-10); none exist in v1, the rule is tested with a test provider."""

    def has(self, provider_id: str) -> bool: ...

    def grant(self, provider_id: str) -> None: ...

    def revoke(self, provider_id: str) -> None: ...


ResponseMode = Literal["words", "cue", "both"]


class ResponseCatalog(Protocol):
    """Standard response texts (D24, RSP-1 ... RSP-7): shipped files merged with the user file."""

    def text(self, code: str, language: str) -> str | None:
        """User edits applied; a random variant; None: no text in that language (RSP-4)."""
        ...

    def mode(self, code: str, language: str) -> ResponseMode:
        """The code's own mode, else ``responses.mode`` (RSP-5)."""
        ...

    def languages(self) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class ResponseEntry:
    """One response of one language on the Responses page (RSP-3). ``text``: the user's text if edited,
    else the shipped one; a tuple holds variants (RSP-7). ``mode``: the code's own mode, None for the
    global ``responses.mode``."""

    code: str
    text: str | tuple[str, ...] | None
    default_text: str | tuple[str, ...] | None
    mode: str | None
    default_mode: str | None
    edited: bool


class ResponseAdmin(Protocol):
    """core -> ui: the user's response texts and modes, written to ``responses.yaml`` (RSP-3)."""

    def entries(self, language: str) -> list[ResponseEntry]: ...

    def set(self, language: str, code: str, text: str | list[str] | None, mode: str | None) -> list[str]:
        """Replace the user's entry for ``code``; None leaves that field to the shipped file. Returns
        the errors; nothing changes on errors."""
        ...

    def restore(self, language: str, code: str) -> None:
        """"Restore default": the code leaves ``responses.yaml``."""
        ...
