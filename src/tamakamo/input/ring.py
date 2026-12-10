# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ring buffer of samples addressed by absolute position (ported from the prototype).

The absolute position is the common time axis of every stage: a detector reports its trigger by
position, the command recogniser takes audio from before the trigger, and timings need no clock.
"""

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._end = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def end(self) -> int:
        """Position of the next sample to be written."""
        return self._end

    @property
    def start(self) -> int:
        """Oldest position still held."""
        return max(0, self._end - self._capacity)

    def write(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = x.size
        if n == 0:
            return
        if n >= self._capacity:
            x = x[-self._capacity :]
            first = (self._end + n - self._capacity) % self._capacity
        else:
            first = self._end % self._capacity
        head = min(x.size, self._capacity - first)
        self._buf[first : first + head] = x[:head]
        self._buf[: x.size - head] = x[head:]
        self._end += n

    def skip_to(self, position: int) -> None:
        """Move the end forward, filling with silence (a gap in the input)."""
        if position > self._end:
            self.write(np.zeros(position - self._end, dtype=np.float32))

    def read(self, begin: int, end: int | None = None) -> np.ndarray:
        """Copy of [begin, end), clipped to what is held."""
        end = self._end if end is None else min(end, self._end)
        begin = max(begin, self.start)
        if end <= begin:
            return np.zeros(0, dtype=np.float32)
        first = begin % self._capacity
        n = end - begin
        head = min(n, self._capacity - first)
        return np.concatenate((self._buf[first : first + head], self._buf[: n - head]))
