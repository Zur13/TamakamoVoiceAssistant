# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Error classes of the contracts (ARC-11).

Rule (architecture 3.3, rule 5): an exception never crosses a port boundary. A provider may raise these
classes inside its own call; the module that owns the call catches every exception there and turns it
into an error event or an error result (for example ``LlmDelta(error=...)``, ``ActionError``,
``RequestData(error=...)``). Code that calls a port therefore needs no ``try`` for the port's own
failures, only for programming errors it wants to log.
"""


class TamakamoError(Exception):
    """Base class of every error the contracts define."""


class ContractVersionError(TamakamoError):
    """A provider, pipeline or action source was written for another contract version."""

    def __init__(self, kind: str, provider_id: str, declared: int, current: int) -> None:
        super().__init__(
            f"{kind} provider {provider_id!r} declares api {declared}, the app provides api {current}"
        )
        self.kind = kind
        self.provider_id = provider_id
        self.declared = declared
        self.current = current


class ProviderError(TamakamoError):
    """A provider failed; ``code`` is a stable machine-readable code, never user text.

    Codes that are also response codes (``llm_unavailable``, ``llm_timeout`` ...) are passed through to
    the response the user hears.
    """

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class ConsentRequiredError(TamakamoError):
    """An online provider was requested without the user's consent, or while "offline only" is on (ARC-10)."""

    def __init__(self, provider_id: str, offline_only: bool) -> None:
        reason = "offline only is on" if offline_only else "no consent"
        super().__init__(f"online provider {provider_id!r} refused: {reason}")
        self.provider_id = provider_id
        self.offline_only = offline_only
