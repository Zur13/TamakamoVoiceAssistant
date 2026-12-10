# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts, version 1: event objects, port protocols, descriptors and versions. No logic.

Every module may import this package; it imports nothing else from ``tamakamo`` (architecture 3.3).
Normative description: ``docs/contracts/contracts.md``.

Submodules by area:

- ``version``: ``CONTRACTS_VERSION``, ``API_VERSIONS``, provider kinds
- ``common``: shared value objects, ``Clock``, ``CancelToken``
- ``errors``: error classes
- ``events``: every bus event, ``EVENT_TYPES``
- ``descriptors``: provider descriptors, setting specs, action type info
- ``core``: ``EventBus``, ``Settings``, ``ProviderRegistry``, ``ConsentStore``, ``ResponseCatalog``
- ``input``, ``commands``, ``history``, ``llm``, ``output``, ``components``, ``platform``: ports by
  providing module
"""

from tamakamo.contracts.version import API_VERSIONS, CONTRACTS_VERSION, PROVIDER_KINDS

__all__ = ["API_VERSIONS", "CONTRACTS_VERSION", "PROVIDER_KINDS"]
