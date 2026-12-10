# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Output contracts: synthesiser, output sinks, playback reference (architecture 5.2, D11, D23, D31)."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from tamakamo.contracts.common import DeviceStatus
from tamakamo.contracts.events import ResultEvent


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    """A voice the synthesiser can use. ``voice_id`` is the catalog component id."""

    voice_id: str
    language: str
    sample_rate: int
    speakers: int = 1


@dataclass(frozen=True, slots=True, eq=False)
class AudioChunk:
    """Synthesised mono ``float32`` samples at ``sample_rate``."""

    samples: np.ndarray
    sample_rate: int


class Synthesizer(Protocol):
    """Provider kind ``synthesizer`` (``piper``)."""

    def voices(self) -> list[VoiceInfo]: ...

    def synthesize(self, text: str, voice_id: str) -> Iterator[AudioChunk]: ...


class OutputSink(Protocol):
    """Provider kind ``output_sink`` (``speech``, ``screen``)."""

    name: str

    def handle(self, event: ResultEvent) -> None:
        """``result.say``, ``result.show``, ``result.done``, ``result.error``."""
        ...

    def hold(self) -> None:
        """Output pause until the intake ends; plays the ``listening`` cue only if no voice sounded."""
        ...

    def resume(self, rewind: str | None) -> None:
        """``output.resume``."""
        ...

    def cancel(self, request_id: str | None) -> None:
        """None: every request."""
        ...


class OutputAdmin(Protocol):
    """output -> ui, app. Voices and their samples are added with the Languages page."""

    def device(self) -> DeviceStatus:
        """The output device in use; ``missing``: the chosen device is absent and the Windows default
        plays (D31)."""
        ...

    def play_cue(self, name: str) -> None:
        """A cue as a preview or confirmation, on the output device at the cue volume."""
        ...

    def play_audio(self, samples: Any, rate: int) -> None:
        """Other audio as a preview (a wake sample): the pages never play sound (section 5.5)."""
        ...

    def preview_response(self, code: str, language: str) -> None:
        """A standard response as it sounds in ``language``, with that language's voice (RSP-3)."""
        ...

    def preview_voice(self, voice: str, language: str) -> None:
        """A sample sentence in ``language`` with ``voice``, before the user chooses it (LNG-6)."""
        ...


class PlaybackListener(Protocol):
    """``EchoStage``; thread-safe, non-blocking, records only (section 5.2, "Playback reference")."""

    def started(self, playback_id: str, device: str, device_time: float | None = None) -> int:
        """The device took the first block. Returns the silence the player plays first, in 16 kHz
        reference samples; that silence is not part of the reference."""
        ...

    def chunk(self, playback_id: str, samples: np.ndarray) -> None:
        """Every block before the device gets it: 16 kHz mono, after app volume."""
        ...

    def stopped(self, playback_id: str, played: int) -> None:
        """``played``: samples the device will actually play, by the player's estimate."""
        ...


class PlaybackReference(Protocol):
    """output -> input (RUN-11)."""

    def subscribe(self, listener: PlaybackListener) -> None: ...
