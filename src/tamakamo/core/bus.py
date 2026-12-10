# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The event bus (contract ``EventBus``). Delivery rules: ``docs/contracts/contracts.md``.

One mailbox and one delivery thread per subscription. ``publish`` stamps the event with a global
sequence number and the session time under one lock and appends it to every matching mailbox under
that lock, so each subscription receives events in publication order. Handlers run only on their
subscription's thread, one event at a time; a failing handler is logged and delivery continues.
"""

import logging
import threading
import time
import traceback
from collections import deque
from collections.abc import Mapping
from typing import Any

from tamakamo.contracts.common import Clock
from tamakamo.contracts.core import ALL_TOPICS, Envelope, Handler
from tamakamo.contracts.events import EVENT_TYPES, Event

log = logging.getLogger(__name__)


class EventBus:
    """Thread-safe publish-subscribe bus."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        self._mailboxes: list[_Mailbox] = []
        self._closed = False
        self._delivery_threads: set[int] = set()

    # --- publishing -------------------------------------------------------------------------------

    def publish(self, event: Event) -> None:
        if not isinstance(event, Event) or event.topic not in EVENT_TYPES:
            raise TypeError(f"not a contract event: {type(event).__name__}")
        with self._lock:
            if self._closed:
                log.debug("event dropped after close: %s", event.topic)
                return
            self._seq += 1
            envelope = Envelope(self._seq, self._clock.now(), event)
            for mailbox in self._mailboxes:
                if mailbox.accepts(event.topic):
                    mailbox.put(envelope)

    # --- subscribing ------------------------------------------------------------------------------

    def subscribe(self, name: str, handlers: Mapping[str, Handler], *, envelopes: bool = False) -> "_Mailbox":
        if not handlers:
            raise ValueError("a subscription needs at least one handler")
        unknown = [topic for topic in handlers if topic != ALL_TOPICS and topic not in EVENT_TYPES]
        if unknown:
            raise ValueError(f"unknown topics: {', '.join(sorted(unknown))}")
        mailbox = _Mailbox(self, name, dict(handlers), envelopes)
        with self._lock:
            if self._closed:
                raise RuntimeError("the bus is closed")
            self._mailboxes.append(mailbox)
        mailbox.start()
        return mailbox

    # --- control ----------------------------------------------------------------------------------

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every event published before this call has been handled. For tests and shutdown.

        Returns False on timeout. Must not be called from a handler.
        """
        if threading.get_ident() in self._delivery_threads:
            raise RuntimeError("flush() called from a bus handler would wait for itself")
        with self._lock:
            targets = [(mailbox, mailbox.enqueued) for mailbox in self._mailboxes]
        end = time.monotonic() + timeout
        for mailbox, target in targets:
            if not mailbox.wait_processed(target, max(0.0, end - time.monotonic())):
                return False
        return True

    def close(self, timeout: float = 2.0) -> None:
        """Stop accepting events, let every mailbox drain, join the delivery threads."""
        with self._lock:
            self._closed = True
            mailboxes = list(self._mailboxes)
        for mailbox in mailboxes:
            mailbox.close()
        for mailbox in mailboxes:
            mailbox.join(timeout)

    def _remove(self, mailbox: "_Mailbox") -> None:
        with self._lock:
            if mailbox in self._mailboxes:
                self._mailboxes.remove(mailbox)

    def _register_thread(self, ident: int, running: bool) -> None:
        with self._lock:
            if running:
                self._delivery_threads.add(ident)
            else:
                self._delivery_threads.discard(ident)


class _Mailbox:
    """A subscription: ordered queue plus delivery thread (contract ``Subscription``)."""

    def __init__(self, bus: EventBus, name: str, handlers: dict[str, Handler], envelopes: bool) -> None:
        self.name = name
        self._thread = threading.Thread(target=self._run, name=f"bus:{name}", daemon=True)
        self._bus = bus
        self._handlers = handlers
        self._envelopes = envelopes
        self._cond = threading.Condition()
        self._queue: deque[Envelope] = deque()
        self.enqueued = 0
        self.processed = 0
        self._cancelled = False
        self._closing = False

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def accepts(self, topic: str) -> bool:
        return topic in self._handlers or ALL_TOPICS in self._handlers

    def put(self, envelope: Envelope) -> None:
        with self._cond:
            if self._cancelled or self._closing:
                return
            self._queue.append(envelope)
            self.enqueued += 1
            self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            self._cancelled = True
            self._cond.notify_all()
        self._bus._remove(self)

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()

    def wait_processed(self, target: int, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self.processed >= target, timeout)

    def _run(self) -> None:
        ident = threading.get_ident()
        self._bus._register_thread(ident, True)
        try:
            self._loop()
        finally:
            self._bus._register_thread(ident, False)

    def _loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._queue or self._cancelled or self._closing)
                if self._cancelled:
                    self._queue.clear()
                    self.processed = self.enqueued
                    self._cond.notify_all()
                    return
                if not self._queue:
                    return  # closing and drained
                envelope = self._queue.popleft()
            self._deliver(envelope)
            with self._cond:
                self.processed += 1
                self._cond.notify_all()

    def _deliver(self, envelope: Envelope) -> None:
        handler = self._handlers.get(envelope.topic) or self._handlers[ALL_TOPICS]
        payload: Any = envelope if self._envelopes else envelope.event
        try:
            handler(payload)
        except Exception as exc:  # noqa: BLE001 - a handler failure never stops delivery (rule 5)
            # The exception message may contain request text (SEC-3): log its type and frames only.
            frames = "".join(traceback.format_tb(exc.__traceback__))
            log.error(
                "handler of %s failed on %s (seq %d): %s\n%s",
                self.name,
                envelope.topic,
                envelope.seq,
                type(exc).__name__,
                frames,
            )
