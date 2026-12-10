# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract versions (ARC-11).

Every provider kind, the event set and the action execution contract carry an integer version.
An incompatible change raises the version of what it changes; a compatible addition (a new optional
field with a default, a new event, a new port) does not. A provider or pipeline declares the version it
was written for in its descriptor (``api``); ``core`` refuses to connect it unless that version equals
the version here.
"""

from typing import Final, Literal

CONTRACTS_VERSION: Final = 1
"""Version of the contracts package as a whole: the highest of the versions below."""

ProviderKind = Literal[
    "llm",
    "audio_pipeline",
    "data_recognizer",
    "synthesizer",
    "wake_detector",
    "command_recognizer",
    "vad",
    "audio_source",
    "echo_canceller",
    "input_source",
    "output_sink",
]
"""Provider kinds of architecture 3.4 (ARC-3)."""

PROVIDER_KINDS: Final[tuple[ProviderKind, ...]] = ProviderKind.__args__  # type: ignore[attr-defined]

API_VERSIONS: Final[dict[str, int]] = {
    # provider kinds
    "llm": 1,
    "audio_pipeline": 1,
    "data_recognizer": 1,
    "synthesizer": 1,
    "wake_detector": 1,
    "command_recognizer": 1,
    "vad": 1,
    "audio_source": 1,
    "echo_canceller": 1,
    "input_source": 1,
    "output_sink": 1,
    # contracts that are not provider kinds
    "events": 1,
    "actions": 1,  # action types and the execution contract (ARC-16, ARC-17)
}
"""Current version per provider kind and per non-provider contract."""
