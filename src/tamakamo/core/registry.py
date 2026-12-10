# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider registry, contract version check and online rules (ARC-3, ARC-4, ARC-10, ARC-11, ARC-13)."""

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tamakamo.contracts.core import ConsentStore
from tamakamo.contracts.descriptors import ActionTypeInfo, ProviderDescriptor
from tamakamo.contracts.errors import ConsentRequiredError, ContractVersionError, ProviderError
from tamakamo.contracts.version import API_VERSIONS, ProviderKind
from tamakamo.core.schema import Errors, spec_from_settings

Factory = Callable[[Mapping[str, Any]], Any]


def check_api(kind: str, provider_id: str, declared: int) -> None:
    """Raise ``ContractVersionError`` unless ``declared`` equals the current version of ``kind``."""
    current = API_VERSIONS[kind]
    if declared != current:
        raise ContractVersionError(kind, provider_id, declared, current)


def check_action_types(infos: Sequence[ActionTypeInfo]) -> None:
    """Version check of an action type source (ARC-16, ARC-17)."""
    for info in infos:
        check_api("actions", info.id, info.api)


def validate_provider_settings(descriptor: ProviderDescriptor, values: Any, path: str = "") -> tuple[dict[str, Any], Errors]:
    """Normalise settings against the descriptor's schema; defaults fill missing keys."""
    errors: Errors = []
    out = spec_from_settings(descriptor.settings).check(values or {}, path, errors)
    return out, errors


@dataclass(frozen=True)
class _Entry:
    descriptor: ProviderDescriptor
    factory: Factory


class ProviderRegistry:
    """Providers by kind and id (contract ``ProviderRegistry``); thread-safe."""

    def __init__(self, consents: ConsentStore, offline_only: Callable[[], bool]) -> None:
        self._consents = consents
        self._offline_only = offline_only
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._lock = threading.Lock()

    def register(self, descriptor: ProviderDescriptor, factory: Factory) -> None:
        """Register by descriptor (ARC-13). The version is checked when the provider is created."""
        if descriptor.kind not in API_VERSIONS:
            raise ValueError(f"unknown provider kind {descriptor.kind!r}")
        key = (descriptor.kind, descriptor.id)
        with self._lock:
            if key in self._entries:
                raise ValueError(f"{descriptor.kind} provider {descriptor.id!r} is already registered")
            self._entries[key] = _Entry(descriptor, factory)

    def descriptors(self, kind: ProviderKind) -> list[ProviderDescriptor]:
        with self._lock:
            return [e.descriptor for (k, _), e in self._entries.items() if k == kind]

    def descriptor(self, kind: ProviderKind, provider_id: str) -> ProviderDescriptor | None:
        with self._lock:
            entry = self._entries.get((kind, provider_id))
        return entry.descriptor if entry else None

    def create(self, kind: ProviderKind, provider_id: str, settings: Mapping[str, Any]) -> Any:
        """Check version, online rules and settings, then call the factory.

        Raises ``ContractVersionError``, ``ConsentRequiredError`` or ``ProviderError``
        (``no_provider``, ``invalid_settings``) to the wiring code in ``app``.
        """
        with self._lock:
            entry = self._entries.get((kind, provider_id))
        if entry is None:
            raise ProviderError("no_provider", f"{kind} provider {provider_id!r} is not registered")
        descriptor = entry.descriptor
        check_api(kind, provider_id, descriptor.api)
        if descriptor.locality == "online":
            offline_only = self._offline_only()
            if offline_only or not self._consents.has(provider_id):
                raise ConsentRequiredError(provider_id, offline_only)
        values, errors = validate_provider_settings(descriptor, settings)
        if errors:
            details = "; ".join(f"{path}: {message}" for path, message in errors)
            raise ProviderError("invalid_settings", details)
        return entry.factory(values)
