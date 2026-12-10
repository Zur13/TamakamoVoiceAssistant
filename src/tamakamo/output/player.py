# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's one player (D31; sections 5.2 "Playback reference" and "PortAudio owner", 6.11 item 2, 6.13).

``Player`` plays all app sound (answers, responses, cues, samples, previews) on the output device in
WASAPI shared mode. It is the speech sink's ``Player`` (``play``, ``stop``, ``device``), the contract
``PlaybackReference`` (it feeds ``PlaybackListener``s, the ``EchoStage``) and an ``AudioStreamHolder``
of ``AudioHost``. Wiring in ``app``::

    player = Player(host, lambda: settings.get("audio.output_device"), clock=clock)
    host.subscribe(player)            # close and reopen around PortAudio re-initialisation
    player.subscribe(echo_stage)      # playback reference (RUN-11)
    sink = SpeechSink(bus, synthesizer, player, ...)
    # on settings.changed of audio.output_device: player.reopen()

**Device.** The setting is ``auto`` (the Windows default output device, followed) or
``{name, hostapi}`` (a full WASAPI endpoint name; a bare name string is accepted too). The player
resolves it through ``AudioHost.device_index("output", ...)``. A chosen device that is not listed: the
Windows default plays; ``device()`` then gives the default's full name with ``missing`` True and
``follows_default`` False (``name`` is always the endpoint actually in use, as the contract says; the
chosen name is in the setting). Nothing listed at all: ``name`` is empty. The resolution is renewed by
``reopen_streams`` (after every re-initialisation, so a returning device is used again) and by
``reopen`` (a new choice reopens only the player). Every change of the device in use is logged
(without names) and reported to the optional ``on_device_change``; the echo canceller sees it in the
``device`` argument of ``PlaybackListener.started``.

**Stream strategy.** A callback ``sounddevice.OutputStream`` in shared mode (never exclusive) at the
device's mix rate and channel count; ``auto_convert`` only as a fallback when that open fails. The
stream opens on demand, stays open while sounds follow each other and closes after ``linger_s`` of
silence (5 s by default). Consecutive sentences and cues therefore start without open latency, while
an idle app holds no stream: an open render stream keeps a Bluetooth link in its audio profile and
makes Windows hold a "system required" power request, so the computer would never sleep.

**Conversion.** Sounds arrive mono at any rate (Piper 22050 Hz, cues 16 kHz). ``resample`` is a
polyphase Kaiser-windowed sinc (16 zero crossings, beta 8.6, cut-off at 0.945 of the lower Nyquist
frequency, unity gain per phase): about 80 dB of alias rejection. Each sound is converted once to the
device rate and once to the 16 kHz reference before it starts; mono goes to the first two channels
(front left and right), further channels stay silent.

**Playback reference.** Every stretch the device plays without a gap is one playback with its own id.
In the audio callback, when the device takes the first block of a sound, the player calls
``started(playback_id, device_name, device_time)`` on each listener; the largest returned pad (16 kHz
samples) is played as silence first, converted to device frames, and is not part of the reference.
Each block of the sound goes to ``chunk`` (16 kHz mono, as given to ``play``: the sink has applied the
volume) before the device gets it; ``stopped`` gives the reference samples handed to the device, less
an estimate of the buffered audio PortAudio discards when a stream is closed under a sound.
``device_time`` is the session time when the block reaches the converter (``Clock.now()`` plus
PortAudio's DAC delay), or None without a clock. Listeners run on the audio thread: thread-safe,
non-blocking, records only.

**Stop and failures.** ``stop()`` never blocks: the next callback (about 10 ms) fades the sound out
over 5 ms and ends it, so ``play`` returns False within about 20 ms. A re-initialisation under a sound
suspends it and continues it on the reopened device after the gap (a new playback id). A stream that
cannot open, ends by itself, or stalls (no callback for ``STALL_S``) never raises out of ``play``:
``play`` returns False after a short pause (the sink retries the sentence, so a lost device does not
spin) and the log gets a code once per failure kind. Nothing of what is spoken is ever logged.

Threads: ``play`` blocks its caller (the speech worker); ``stop``, ``device`` and ``subscribe`` may be
called from any thread; listeners are called on the PortAudio thread.
"""

import functools
import itertools
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tamakamo.contracts.common import Clock, DeviceStatus
from tamakamo.contracts.input import SAMPLE_RATE
from tamakamo.contracts.output import PlaybackListener
from tamakamo.contracts.platform import AudioHost

log = logging.getLogger(__name__)

REF_RATE = SAMPLE_RATE
"""Rate of the playback reference (16 kHz mono)."""

LINGER_S = 5.0
"""An idle stream closes after this long without sound."""

FADE_S = 0.005
"""Fade-out on ``stop``, so a cut does not click."""

STALL_S = 2.0
"""No callback for this long while a sound waits: the stream is broken."""

STOP_GRACE_S = 0.1
"""After ``stop`` a stalled callback is not waited for longer than this."""

REOPEN_WAIT_S = 5.0
"""A sound waits this long for ``reopen_streams`` after ``close_streams``."""

FAIL_PAUSE_S = 0.5
"""``play`` waits this long before returning False on a failure (interrupted by ``stop``)."""

TAIL_MAX_S = 0.25
"""After the last block ``play`` waits for the output latency, at most this long."""

_POLL_S = 0.02


# --- resampling --------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _polyphase(up: int, down: int, zero_crossings: int = 16, rolloff: float = 0.945, beta: float = 8.6) -> tuple[np.ndarray, int]:
    """Kaiser-windowed sinc low-pass at ``up`` times the input rate, as a table ``[phase, tap]``
    (taps reversed for a dot product with an input window), and the filter's half length."""
    cutoff = rolloff * 0.5 / max(up, down)  # cycles per sample at the up-sampled rate
    half = int(math.ceil(zero_crossings / (2.0 * cutoff)))
    length = 2 * half + 1
    n = np.arange(-half, half + 1, dtype=np.float64)
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.kaiser(length, beta)
    taps = -(-length // up)
    padded = np.zeros(taps * up, dtype=np.float64)
    padded[:length] = h
    table = padded.reshape(taps, up).T  # table[r, j] = h[r + j * up]
    table = table / table.sum(axis=1, keepdims=True)  # unity gain at DC for every phase
    return np.ascontiguousarray(table[:, ::-1], dtype=np.float32), half


def resample(samples: np.ndarray, src_rate: int, dst_rate: int, block: int = 8192) -> np.ndarray:
    """Mono ``float32`` from ``src_rate`` to ``dst_rate``; ``ceil(n * dst / src)`` samples, no delay."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    if src_rate == dst_rate or x.size == 0:
        return x.copy()
    g = math.gcd(int(src_rate), int(dst_rate))
    up, down = int(dst_rate) // g, int(src_rate) // g
    table, half = _polyphase(up, down)
    taps = table.shape[1]
    n_out = (x.size * up + down - 1) // down
    padded = np.concatenate([np.zeros(taps - 1, np.float32), x, np.zeros(taps + 1, np.float32)])
    windows = sliding_window_view(padded, taps)  # windows[s] = x[s - taps + 1 ... s]
    out = np.empty(n_out, dtype=np.float32)
    for start in range(0, n_out, block):
        m = np.arange(start, min(start + block, n_out), dtype=np.int64)
        t = m * down + half  # time at the up-sampled rate, plus the filter's half length
        newest = t // up  # the newest input sample under the filter
        phase = t - newest * up
        out[start : start + m.size] = np.einsum("ij,ij->i", windows[newest], table[phase])
    return out


def _mono(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    x = x.astype(np.float32, copy=False)
    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    return x.reshape(-1)


# --- the stream ----------------------------------------------------------------------------------------


class OutputStreamLike(Protocol):
    """What the player needs of ``sounddevice.OutputStream``."""

    samplerate: float
    channels: int
    latency: float

    def start(self) -> None: ...

    def abort(self) -> None: ...

    def close(self) -> None: ...


StreamCallback = Callable[[np.ndarray, int, Any, Any], None]
StreamFactory = Callable[[int, StreamCallback, Callable[[], None]], OutputStreamLike]
"""``factory(portaudio_index, callback, finished_callback)`` returns an opened, not started stream."""


def open_wasapi_stream(index: int, callback: StreamCallback, finished: Callable[[], None]) -> OutputStreamLike:
    """The default factory: a shared-mode WASAPI ``float32`` stream at the device's mix format."""
    import sounddevice as sd

    info = sd.query_devices(index)
    rate = int(info["default_samplerate"])
    channels = max(1, int(info["max_output_channels"]))
    error: Exception | None = None
    for auto_convert in (False, True):
        try:
            return sd.OutputStream(  # type: ignore[no-any-return]
                device=index,
                samplerate=rate,
                channels=channels,
                dtype="float32",
                latency="low",
                callback=callback,
                finished_callback=finished,
                extra_settings=sd.WasapiSettings(exclusive=False, auto_convert=auto_convert),
            )
        except sd.PortAudioError as exc:
            error = exc
    assert error is not None
    raise error


def _error_code(exc: BaseException) -> str:
    """Exception class, PortAudio error number and, for a host error (-9999), the host API's own code
    (a WASAPI HRESULT, which names the cause); never a message (it may name devices)."""
    args = getattr(exc, "args", ())
    if len(args) >= 2 and isinstance(args[1], int):
        code = f"{type(exc).__name__}:{args[1]}"
        host = args[2] if len(args) >= 3 else None
        if isinstance(host, tuple) and len(host) >= 2 and isinstance(host[1], int) and host[1]:
            code += f" host 0x{host[1] & 0xFFFFFFFF:08X}"
        return code
    return type(exc).__name__


def _chosen_name(value: Any) -> str | None:
    """The full endpoint name of ``audio.output_device``, None for ``auto``."""
    if isinstance(value, Mapping):
        name = value.get("name")
        return name if isinstance(name, str) and name else None
    if isinstance(value, str) and value and value != "auto":
        return value
    return None


@dataclass(frozen=True)
class _Target:
    index: int | None
    status: DeviceStatus


class _Sound:
    """One ``play`` call. Fields after ``ref`` change under the player's lock only."""

    def __init__(self, src: np.ndarray, src_rate: int, ref: np.ndarray) -> None:
        self.src = src
        self.src_rate = src_rate
        self.ref = ref
        self.dev: np.ndarray | None = None  # the sound at the device rate
        self.dev_rate = 0
        self.pos = 0  # device frames of the sound handed to the device
        self.playback: str | None = None  # the current playback id; None between playbacks
        self.playback_frames = 0  # device frames of the sound in the current playback
        self.pad = 0  # device frames of silence still to play before the sound
        self.ref_sent = 0  # reference samples given in the current playback
        self.started = False  # the device took the first block (on_start)
        self.stop = False
        self.result: bool | None = None
        self.listener_failed = False


class Player:
    """Speech sink ``Player``, contract ``PlaybackReference`` and ``AudioStreamHolder`` (D31)."""

    def __init__(
        self,
        host: AudioHost,
        device_setting: Callable[[], Any] = lambda: "auto",
        *,
        stream_factory: StreamFactory | None = None,
        clock: Clock | None = None,
        on_device_change: Callable[[DeviceStatus], None] | None = None,
        linger_s: float = LINGER_S,
    ) -> None:
        self._host = host
        self._setting = device_setting
        self._factory: StreamFactory = stream_factory or open_wasapi_stream
        self._clock = clock
        self._on_device_change = on_device_change
        self._linger_s = linger_s
        self._cond = threading.Condition(threading.RLock())  # state shared with the audio callback
        self._stream_lock = threading.Lock()  # opening and closing streams
        self._play_lock = threading.Lock()  # one sound at a time
        self._listeners: tuple[PlaybackListener, ...] = ()
        self._ids = itertools.count(1)
        # under _cond
        self._stream: OutputStreamLike | None = None
        self._stream_token = 0
        self._rate = 0
        self._latency = 0.0
        self._status: DeviceStatus | None = None
        self._current: _Sound | None = None
        self._stop_gen = 0
        self._epoch = 0  # grows with every close_streams
        self._reinit_since: float | None = None  # close_streams came, reopen_streams not yet
        self._broken = False
        self._ticks = 0  # callbacks of the open stream
        self._underflows = 0
        self._callback_errors = 0
        self._idle_token = 0
        self._timer: threading.Timer | None = None
        self._closed = False
        self._last_code: str | None = None

    # --- PlaybackReference -----------------------------------------------------------------------------

    def subscribe(self, listener: PlaybackListener) -> None:
        with self._cond:
            self._listeners = (*self._listeners, listener)

    # --- Player (speech sink) --------------------------------------------------------------------------

    def play(self, samples: np.ndarray, rate: int, on_start: Callable[[], None]) -> bool:
        """Blocks until the sound ended (True) or was stopped or failed (False); never raises."""
        try:
            with self._play_lock:
                return self._play(samples, int(rate), on_start)
        except Exception as exc:  # noqa: BLE001 - output never stops the app (NFR-5)
            self._report("play_failed", exc)
            return False

    def stop(self) -> None:
        """Cut the current sound (about 20 ms); never blocks. Without a sound it does nothing."""
        with self._cond:
            self._stop_gen += 1
            sound = self._current
            if sound is not None and sound.result is None:
                sound.stop = True
                if sound.playback is None and (self._stream is None or self._reinit_since is not None or sound.dev is None):
                    self._finish(sound, False)
            self._cond.notify_all()

    def device(self) -> DeviceStatus:
        """The output device in use, or that will be used by the next sound (contract ``OutputAdmin``)."""
        with self._cond:
            status = self._status
        if status is not None:
            return status
        target = self._resolve()
        with self._cond:
            if self._status is None:
                self._set_status(target.status)
            return self._status  # type: ignore[return-value]

    # --- AudioStreamHolder -----------------------------------------------------------------------------

    def close_streams(self) -> None:
        """Before PortAudio terminates: close the stream; a sound in progress waits for the reopen."""
        with self._stream_lock:
            with self._cond:
                self._reinit_since = time.monotonic()
                self._epoch += 1
            self._close_stream_locked()

    def reopen_streams(self) -> None:
        """After PortAudio restarted, or after ``close_streams`` for a new choice: resolve the device
        again and reopen if a sound waits (an idle player opens at its next sound)."""
        with self._cond:
            epoch = self._epoch
        target = self._resolve()
        failed: _Sound | None = None
        with self._stream_lock:
            with self._cond:
                if self._epoch != epoch:
                    return  # another close_streams came meanwhile; its own reopen follows
                self._reinit_since = None
                changed = self._set_status(target.status)
                sound = self._current if self._current is not None and self._current.result is None else None
                open_before = self._stream is not None
                self._cond.notify_all()
            if open_before:
                self._close_stream_locked()  # a reopen without close_streams first never leaks a stream
            with self._cond:
                self._broken = False
            if sound is not None and not self._open_locked(target):
                failed = sound
        if failed is not None:
            with self._cond:
                self._finish(failed, False)
        self._device_changed(changed)

    def reopen(self) -> None:
        """``audio.output_device`` changed: reopen only the player, without re-initialisation."""
        self.close_streams()
        self.reopen_streams()

    def close(self) -> None:
        """App exit: stop the sound and close the stream."""
        with self._cond:
            self._closed = True
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        self.stop()
        with self._stream_lock:
            self._close_stream_locked()

    # --- playing ---------------------------------------------------------------------------------------

    def _play(self, samples: np.ndarray, rate: int, on_start: Callable[[], None]) -> bool:
        with self._cond:
            if self._closed:
                return False
            gen = self._stop_gen
        if rate <= 0:
            raise ValueError("rate must be positive")
        src = np.clip(_mono(samples), -1.0, 1.0)
        if src.size == 0:
            return True
        ref = np.clip(resample(src, rate, REF_RATE), -1.0, 1.0)
        sound = _Sound(src, rate, ref)
        with self._cond:
            if self._stop_gen != gen or self._closed:
                return False
            self._current = sound
            self._idle_token += 1  # an idle close waiting now does nothing
        result = False
        try:
            if self._ensure_stream():
                self._prepare(sound)
                result = self._wait(sound, on_start)
            else:
                with self._cond:
                    self._finish(sound, False)
            return result
        finally:
            with self._cond:
                if sound.result is None:
                    self._finish(sound, False)
                if self._current is sound:
                    self._current = None
                listener_failed = sound.listener_failed
                underflows, self._underflows = self._underflows, 0
                callback_errors, self._callback_errors = self._callback_errors, 0
            if listener_failed:
                self._report("listener_failed")
            if underflows:
                log.info("output underflows: %d", underflows)
            if callback_errors:
                self._report("callback_failed")
            if result:
                self._last_code = None
                self._wait_tail(gen)
            elif not sound.stop:
                self._fail_pause(gen)
            self._schedule_idle_close()

    def _wait(self, sound: _Sound, on_start: Callable[[], None]) -> bool:
        notified = False
        last_ticks = -1
        last_change = time.monotonic()
        stop_seen: float | None = None
        broken = False
        while True:
            with self._cond:
                if sound.result is None and not (sound.started and not notified):
                    self._cond.wait(_POLL_S)
                now = time.monotonic()
                if sound.result is None:
                    if sound.stop:
                        stop_seen = stop_seen if stop_seen is not None else now
                        if now - stop_seen > STOP_GRACE_S:
                            self._finish(sound, False, estimate=True)
                    elif self._reinit_since is not None:
                        last_change = now
                        if now - self._reinit_since > REOPEN_WAIT_S:
                            self._report("reopen_timeout")
                            self._finish(sound, False, estimate=True)
                    elif self._broken:
                        broken = True
                        self._report("stream_ended")
                        self._finish(sound, False, estimate=True)
                    elif self._ticks != last_ticks:
                        last_ticks = self._ticks
                        last_change = now
                    elif now - last_change > STALL_S:
                        broken = self._broken = True
                        self._report("stream_stalled")
                        self._finish(sound, False, estimate=True)
                call_start = sound.started and not notified
                result = sound.result
            if call_start:
                notified = True
                try:
                    on_start()
                except Exception as exc:  # noqa: BLE001 - the sink's problem, the sound plays on
                    self._report("on_start_failed", exc)
            if result is not None:
                break
        if broken:
            with self._stream_lock:
                with self._cond:
                    still = self._broken
                if still:
                    self._close_stream_locked()
        return result

    def _ensure_stream(self) -> bool:
        """An open stream, or a re-initialisation that will open one; False if none can open."""
        for _ in range(3):
            with self._cond:
                if self._reinit_since is not None:
                    if time.monotonic() - self._reinit_since < REOPEN_WAIT_S:
                        return True  # reopen_streams opens for the waiting sound
                    self._reinit_since = None  # the host never reopened: try on our own
                if self._stream is not None and not self._broken:
                    return True
                epoch = self._epoch
            target = self._resolve()
            with self._stream_lock:
                with self._cond:
                    if self._epoch != epoch or self._reinit_since is not None:
                        continue
                    if self._stream is not None and not self._broken:
                        return True
                    broken = self._stream is not None
                if broken:
                    self._close_stream_locked()
                with self._cond:
                    changed = self._set_status(target.status)
                ok = self._open_locked(target)
            self._device_changed(changed)
            return ok
        return False

    def _prepare(self, sound: _Sound) -> None:
        """The sound at the stream's rate, computed outside the lock."""
        with self._cond:
            rate = self._rate
            ready = sound.dev_rate == rate
        if rate <= 0 or ready:
            return
        dev = np.clip(resample(sound.src, sound.src_rate, rate), -1.0, 1.0)
        with self._cond:
            if self._rate == rate and sound.dev_rate != rate:
                self._set_dev(sound, dev, rate)

    @staticmethod
    def _set_dev(sound: _Sound, dev: np.ndarray, rate: int) -> None:
        if sound.dev is not None and sound.dev_rate > 0:
            sound.pos = min(dev.size, round(sound.pos * rate / sound.dev_rate))
        sound.dev = dev
        sound.dev_rate = rate

    def _wait_tail(self, gen: int) -> None:
        """The last block is in the device buffer; wait until it has been heard."""
        with self._cond:
            tail = min(self._latency, TAIL_MAX_S)
            if tail > 0:
                self._cond.wait_for(lambda: self._stop_gen != gen or self._closed, timeout=tail)

    def _fail_pause(self, gen: int) -> None:
        """The sink plays a failed sentence again; a short pause keeps a lost device from spinning."""
        with self._cond:
            self._cond.wait_for(lambda: self._stop_gen != gen or self._closed, timeout=FAIL_PAUSE_S)

    # --- the audio callback (PortAudio thread) -----------------------------------------------------------

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        try:
            outdata.fill(0)
            with self._cond:
                self._ticks += 1
                if status:
                    self._underflows += 1
                sound = self._current
                if (
                    sound is None
                    or sound.result is not None
                    or sound.dev is None
                    or sound.dev_rate != self._rate
                    or self._reinit_since is not None
                ):
                    return
                self._render(sound, outdata, frames, time_info)
        except Exception:  # noqa: BLE001 - nothing may raise into PortAudio
            outdata.fill(0)
            self._callback_errors += 1

    def _render(self, sound: _Sound, out: np.ndarray, frames: int, time_info: Any) -> None:
        assert sound.dev is not None
        rate = self._rate
        written = 0
        if sound.playback is None:
            if sound.stop:
                self._finish(sound, False)
                return
            playback = f"pb-{next(self._ids)}"
            sound.playback = playback
            sound.playback_frames = 0
            sound.ref_sent = 0
            pad = 0
            device = self._status.name if self._status is not None else ""
            device_time = self._device_time(time_info)
            for listener in self._listeners:
                try:
                    pad = max(pad, int(listener.started(playback, device, device_time) or 0))
                except Exception:  # noqa: BLE001
                    sound.listener_failed = True
            sound.pad = round(pad * rate / REF_RATE) if pad > 0 else 0
            if not sound.started:
                sound.started = True
                self._cond.notify_all()
        if sound.pad > 0:
            if sound.stop:
                self._finish(sound, False)
                return
            written = min(sound.pad, frames)
            sound.pad -= written
            if written == frames:
                return
        left = sound.dev.size - sound.pos
        n = min(frames - written, left)
        if sound.stop:
            n = min(n, max(1, round(rate * FADE_S)))
        end = sound.pos + n
        r0 = min(sound.ref.size, sound.pos * REF_RATE // rate)
        r1 = sound.ref.size if end >= sound.dev.size else min(sound.ref.size, end * REF_RATE // rate)
        block = sound.dev[sound.pos : end]
        ref = sound.ref[r0:r1]
        if sound.stop:
            block = block * np.linspace(1.0, 0.0, block.size, dtype=np.float32)
            ref = ref * np.linspace(1.0, 0.0, ref.size, dtype=np.float32)
        out[written : written + n, 0] = block
        if out.shape[1] > 1:
            out[written : written + n, 1] = block
        sound.pos = end
        sound.playback_frames += n
        if ref.size:
            for listener in self._listeners:
                try:
                    listener.chunk(sound.playback, ref)  # type: ignore[arg-type]
                except Exception:  # noqa: BLE001
                    sound.listener_failed = True
            sound.ref_sent += ref.size
        if sound.stop:
            self._finish(sound, False)
        elif sound.pos >= sound.dev.size:
            self._finish(sound, True)

    def _device_time(self, time_info: Any) -> float | None:
        if self._clock is None:
            return None
        try:
            delay = float(time_info.outputBufferDacTime) - float(time_info.currentTime)
        except (AttributeError, TypeError, ValueError):
            delay = 0.0
        if not 0.0 <= delay <= 1.0:
            delay = 0.0  # a host API without DAC times
        return self._clock.now() + delay

    def _finish(self, sound: _Sound, result: bool, estimate: bool = False) -> None:
        """End a sound (under ``_cond``): ``stopped`` for its playback, wake ``play``."""
        if sound.result is not None:
            return
        self._end_playback(sound, estimate)
        sound.result = result
        self._cond.notify_all()

    def _end_playback(self, sound: _Sound, estimate: bool) -> None:
        """``stopped`` with the reference samples the device will play. ``estimate``: the stream is
        closed or stalled, so the audio still buffered (about the output latency) is taken as lost."""
        if sound.playback is None:
            return
        played = sound.ref_sent
        if estimate and sound.dev_rate > 0:
            lost = min(sound.playback_frames, round(self._latency * sound.dev_rate))
            sound.pos = max(0, sound.pos - lost)
            played = max(0, played - lost * REF_RATE // sound.dev_rate)
        for listener in self._listeners:
            try:
                listener.stopped(sound.playback, played)
            except Exception:  # noqa: BLE001
                sound.listener_failed = True
        sound.playback = None
        sound.pad = 0

    def _on_stream_finished(self, token: int) -> None:
        """PortAudio's finished callback: the stream ended without our close (device lost, error)."""
        with self._cond:
            if token == self._stream_token and self._stream is not None:
                self._broken = True
                self._cond.notify_all()

    # --- opening and closing (under _stream_lock) --------------------------------------------------------

    def _open_locked(self, target: _Target) -> bool:
        if target.index is None:
            self._report("no_output_device")
            return False
        with self._cond:
            self._stream_token += 1
            token = self._stream_token
        stream: OutputStreamLike | None = None
        try:
            stream = self._factory(target.index, self._callback, functools.partial(self._on_stream_finished, token))
            rate = int(round(float(stream.samplerate)))
            latency = float(stream.latency or 0.0)
            with self._cond:
                self._stream = stream
                self._rate = rate
                self._latency = max(0.0, latency)
                self._broken = False
                self._ticks = 0
                sound = self._current if self._current is not None and self._current.result is None else None
            if sound is not None:
                self._prepare(sound)
            stream.start()
            return True
        except Exception as exc:  # noqa: BLE001 - a device that cannot open is reported, never raised
            self._report("open_failed", exc)
            with self._cond:
                if self._stream is stream:
                    self._stream = None
                    self._rate = 0
                self._stream_token += 1
            if stream is not None:
                self._shut(stream)
            return False

    def _close_stream_locked(self) -> None:
        """Close the stream; a sound in progress is suspended at what the device will have played."""
        with self._cond:
            stream, self._stream = self._stream, None
            self._stream_token += 1
            self._rate = 0  # the callback renders silence from now on
            self._broken = False
        if stream is not None:
            self._shut(stream)
        with self._cond:
            sound = self._current
            if sound is not None and sound.result is None:
                self._end_playback(sound, estimate=True)

    @staticmethod
    def _shut(stream: OutputStreamLike) -> None:
        for step in (stream.abort, stream.close):
            try:
                step()
            except Exception:  # noqa: BLE001 - a dead device may refuse; the stream is dropped anyway
                pass

    def _schedule_idle_close(self) -> None:
        with self._cond:
            self._idle_token += 1
            token = self._idle_token
            old, self._timer = self._timer, None
            if self._stream is not None and not self._closed:
                self._timer = threading.Timer(self._linger_s, self._idle_close, args=(token,))
                self._timer.daemon = True
                self._timer.start()
        if old is not None:
            old.cancel()

    def _idle_close(self, token: int) -> None:
        with self._stream_lock:
            with self._cond:
                if token != self._idle_token or self._current is not None:
                    return
            self._close_stream_locked()

    # --- the device ----------------------------------------------------------------------------------

    def _resolve(self) -> _Target:
        """The endpoint for the setting: the chosen one, else the Windows default (``missing``)."""
        try:
            chosen = _chosen_name(self._setting())
        except Exception as exc:  # noqa: BLE001
            self._report("setting_failed", exc)
            chosen = None
        try:
            found = self._host.device_index("output", chosen) if chosen else None
            if found is not None:
                return _Target(found[0], DeviceStatus(found[1], False, False))
            default = self._host.device_index("output", None)
        except Exception as exc:  # noqa: BLE001
            self._report("device_lookup_failed", exc)
            default = None
        if default is None:
            return _Target(None, DeviceStatus("", chosen is None, chosen is not None))
        return _Target(default[0], DeviceStatus(default[1], chosen is None, chosen is not None))

    def _set_status(self, status: DeviceStatus) -> DeviceStatus | None:
        """Under ``_cond``; returns the new status if it changed from a known one (the first
        resolution is not a change)."""
        if status == self._status:
            return None
        before = self._status
        self._status = status
        if before is None:
            if status.missing:
                log.info("output device: the chosen device is missing, the Windows default plays")
            return None
        log.info("output device changed: follows_default=%s missing=%s", status.follows_default, status.missing)
        return status

    def _device_changed(self, status: DeviceStatus | None) -> None:
        if status is not None and self._on_device_change is not None:
            try:
                self._on_device_change(status)
            except Exception as exc:  # noqa: BLE001
                self._report("device_change_handler_failed", exc)

    def _report(self, code: str, exc: BaseException | None = None) -> None:
        """Log a failure code once until it changes or a sound plays through."""
        if code == self._last_code:
            return
        self._last_code = code
        if exc is None:
            log.warning("player: %s", code)
        else:
            log.warning("player: %s (%s)", code, _error_code(exc))
