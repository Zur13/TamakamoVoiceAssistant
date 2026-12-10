# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Echo canceller ``speex`` (provider kind ``echo_canceller``; D11, RUN-11, section 6.13).

A ctypes wrapper of the project-built speexdsp 1.2.1 DLL, loaded by full path (architecture 3.3 rule 4,
the listed exception). One instance: the adaptive echo filter plus the Speex preprocessor (residual
echo and noise). Frames are 160 samples (10 ms) at 16 kHz, converted to int16 for the library.

``detect`` is the preprocessor's output, ``speech`` the linear filter output. The preprocessor's output
is one frame behind its input, so the linear output is delayed by one frame too: both share ``lag``.
``process`` and ``reset`` run only on the audio core thread: ctypes releases the GIL and the speex state
is not protected.
"""

import ctypes
import logging
from ctypes import POINTER, byref, c_int, c_int16, c_void_p
from pathlib import Path

import numpy as np

from tamakamo.contracts.descriptors import ProviderDescriptor

log = logging.getLogger(__name__)

DESCRIPTOR = ProviderDescriptor(id="speex", kind="echo_canceller", api=1, title="Speex echo canceller")
NONE_DESCRIPTOR = ProviderDescriptor(id="none", kind="echo_canceller", api=1, title="Off")

FRAME = 160
FILTER_LENGTH = 3200  # 200 ms of echo tail
SAMPLE_RATE = 16000

# include/speex/speex_echo.h and speex_preprocess.h
SPEEX_ECHO_SET_SAMPLING_RATE = 24
SPEEX_PREPROCESS_SET_ECHO_STATE = 24

_libraries: dict[str, ctypes.CDLL] = {}


def load(path: Path) -> ctypes.CDLL:
    """Load the DLL by full path (``PATH`` plays no part); raises ``OSError`` if it is missing or broken."""
    key = str(path)
    if key not in _libraries:
        if not path.is_file():
            raise FileNotFoundError("the speexdsp library is missing")
        lib = ctypes.CDLL(key)
        samples = POINTER(c_int16)
        for name, argtypes, restype in (
            ("speex_echo_state_init", [c_int, c_int], c_void_p),
            ("speex_echo_state_destroy", [c_void_p], None),
            ("speex_echo_state_reset", [c_void_p], None),
            ("speex_echo_ctl", [c_void_p, c_int, c_void_p], c_int),
            ("speex_echo_cancellation", [c_void_p, samples, samples, samples], None),
            ("speex_preprocess_state_init", [c_int, c_int], c_void_p),
            ("speex_preprocess_state_destroy", [c_void_p], None),
            ("speex_preprocess_ctl", [c_void_p, c_int, c_void_p], c_int),
            ("speex_preprocess_run", [c_void_p, samples], c_int),
        ):
            function = getattr(lib, name)
            function.argtypes, function.restype = argtypes, restype
        _libraries[key] = lib
    return _libraries[key]


def _ptr(frame: np.ndarray):  # type: ignore[no-untyped-def]
    return frame.ctypes.data_as(POINTER(c_int16))


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16))


class SpeexCanceller:
    """Contract ``EchoCanceller``."""

    frame = FRAME
    lag = FRAME

    def __init__(self, library: Path, filter_length: int = FILTER_LENGTH) -> None:
        self._lib = load(library)
        self._filter_length = filter_length
        self._echo: int | None = None
        self._pre: int | None = None
        self._create()

    def _create(self) -> None:
        self._echo = self._lib.speex_echo_state_init(FRAME, self._filter_length)
        if not self._echo:
            raise RuntimeError("speex_echo_state_init failed")
        self._lib.speex_echo_ctl(self._echo, SPEEX_ECHO_SET_SAMPLING_RATE, byref(c_int(SAMPLE_RATE)))
        self._pre = self._lib.speex_preprocess_state_init(FRAME, SAMPLE_RATE)
        if not self._pre:
            raise RuntimeError("speex_preprocess_state_init failed")
        self._lib.speex_preprocess_ctl(self._pre, SPEEX_PREPROCESS_SET_ECHO_STATE, self._echo)
        self._previous_linear = np.zeros(FRAME, dtype=np.float32)

    def process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._echo is None:
            raise RuntimeError("the canceller is closed")
        if mic.shape != (FRAME,) or ref.shape != (FRAME,):
            raise ValueError(f"frames of {FRAME} samples are needed")
        m, r = _to_int16(mic), _to_int16(ref)
        linear = np.empty(FRAME, np.int16)
        self._lib.speex_echo_cancellation(self._echo, _ptr(m), _ptr(r), _ptr(linear))
        shaped = linear.copy()
        self._lib.speex_preprocess_run(self._pre, _ptr(shaped))  # in place, one frame behind
        speech, self._previous_linear = self._previous_linear, linear.astype(np.float32) / 32768.0
        return shaped.astype(np.float32) / 32768.0, speech

    def reset(self) -> None:
        """A device switch, reopen or lost blocks (section 6.13): the filter starts over."""
        self.close()
        self._create()

    def close(self) -> None:
        if self._pre:
            self._lib.speex_preprocess_state_destroy(self._pre)  # reads the echo state: freed first
            self._pre = None
        if self._echo:
            self._lib.speex_echo_state_destroy(self._echo)
            self._echo = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


def create(library: Path) -> SpeexCanceller | None:
    """The canceller, or None when the library is missing or fails: listening continues without it."""
    try:
        return SpeexCanceller(library)
    except (OSError, RuntimeError) as exc:
        log.warning("echo canceller unavailable (%s); listening continues without it", type(exc).__name__)
        return None
