# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Event delivery rules (docs/contracts/contracts.md, section 5) and the session clock."""

import logging
import threading
import time
from collections.abc import Iterator

import pytest

from tamakamo.contracts.core import ALL_TOPICS, Envelope
from tamakamo.contracts.events import CommandsChanged, RequestFinished, RequestStageChanged, ResultShow
from tamakamo.core.bus import EventBus
from tamakamo.core.clock import CancelFlag, SessionClock


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        self.value += 0.5
        return self.value


@pytest.fixture
def bus() -> Iterator[EventBus]:
    b = EventBus(SessionClock())
    yield b
    b.close()


def test_delivers_only_subscribed_topics_and_falls_back_to_all(bus: EventBus) -> None:
    finished: list[str] = []
    other: list[str] = []
    bus.subscribe("m", {"request.finished": lambda e: finished.append(e.request_id), ALL_TOPICS: lambda e: other.append(e.topic)})
    bus.publish(RequestFinished("r1"))
    bus.publish(CommandsChanged(2))
    bus.publish(RequestFinished("r2"))
    assert bus.flush()
    assert finished == ["r1", "r2"]
    assert other == ["commands.changed"]


def test_each_subscription_sees_publication_order_across_threads(bus: EventBus) -> None:
    seen: dict[str, list[Envelope]] = {"a": [], "b": []}
    for name in seen:
        bus.subscribe(name, {"request.stage": seen[name].append}, envelopes=True)

    def publisher(n: int) -> None:
        for i in range(400):
            bus.publish(RequestStageChanged(f"t{n}-{i:04d}", "working"))

    threads = [threading.Thread(target=publisher, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bus.flush()

    for name, envelopes in seen.items():
        assert len(envelopes) == 1600, name
        seqs = [e.seq for e in envelopes]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        for n in range(4):  # each publisher's program order is kept
            ids = [e.event.request_id for e in envelopes if e.event.request_id.startswith(f"t{n}-")]
            assert ids == sorted(ids)
    assert [e.seq for e in seen["a"]] == [e.seq for e in seen["b"]]


def test_envelope_carries_session_time() -> None:
    fake_bus = EventBus(FakeClock())
    got: list[Envelope] = []
    fake_bus.subscribe("log", {ALL_TOPICS: got.append}, envelopes=True)
    fake_bus.publish(RequestFinished("r1"))
    fake_bus.publish(RequestFinished("r2"))
    assert fake_bus.flush()
    fake_bus.close()
    assert [(e.seq, e.t) for e in got] == [(1, 0.5), (2, 1.0)]


def test_handlers_of_one_subscription_never_overlap(bus: EventBus) -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def handler(_: object) -> None:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.001)
        with lock:
            active -= 1

    bus.subscribe("m", {"request.finished": handler, "commands.changed": handler})
    for i in range(30):
        bus.publish(RequestFinished(str(i)))
        bus.publish(CommandsChanged(i))
    assert bus.flush()
    assert peak == 1


def test_a_slow_subscription_delays_only_itself(bus: EventBus) -> None:
    release = threading.Event()
    fast_got = threading.Event()
    bus.subscribe("slow", {"request.finished": lambda e: release.wait(5)})
    bus.subscribe("fast", {"request.finished": lambda e: fast_got.set()})
    bus.publish(RequestFinished("r1"))
    assert fast_got.wait(2), "the fast subscription waited for the slow one"
    release.set()
    assert bus.flush()


def test_publish_from_a_handler_is_queued_not_reentrant(bus: EventBus) -> None:
    depth = 0
    order: list[str] = []

    def on_finished(e: RequestFinished) -> None:
        nonlocal depth
        depth += 1
        assert depth == 1
        order.append(f"start {e.request_id}")
        if e.request_id == "r1":
            bus.publish(RequestFinished("r2"))
        order.append(f"end {e.request_id}")
        depth -= 1

    bus.subscribe("m", {"request.finished": on_finished})
    bus.publish(RequestFinished("r1"))
    time.sleep(0.05)
    assert bus.flush()
    assert order == ["start r1", "end r1", "start r2", "end r2"]


def test_handler_failure_is_logged_without_payload_and_delivery_continues(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    got: list[str] = []

    def handler(e: ResultShow) -> None:
        if e.text.startswith("secret"):
            raise ValueError(f"cannot show {e.text}")
        got.append(e.text)

    bus.subscribe("screen", {"result.show": handler})
    with caplog.at_level(logging.ERROR, logger="tamakamo.core.bus"):
        bus.publish(ResultShow("r1", "secret request text"))
        bus.publish(ResultShow("r1", "fine"))
        assert bus.flush()
    assert got == ["fine"]
    assert "screen" in caplog.text and "result.show" in caplog.text and "ValueError" in caplog.text
    assert "secret request text" not in caplog.text


def test_cancel_stops_delivery_even_from_its_own_handler(bus: EventBus) -> None:
    got: list[str] = []
    sub = None

    def handler(e: RequestFinished) -> None:
        got.append(e.request_id)
        assert sub is not None
        sub.cancel()

    sub = bus.subscribe("m", {"request.finished": handler})
    for i in range(5):
        bus.publish(RequestFinished(str(i)))
    assert bus.flush()
    assert got == ["0"]
    assert sub.name == "m"


def test_flush_from_a_handler_is_refused(bus: EventBus) -> None:
    errors: list[str] = []

    def handler(_: object) -> None:
        try:
            bus.flush(0.1)
        except RuntimeError as exc:
            errors.append(str(exc))

    bus.subscribe("m", {"request.finished": handler})
    bus.publish(RequestFinished("r1"))
    assert bus.flush()
    assert errors and "itself" in errors[0]


def test_subscription_and_publish_validation(bus: EventBus) -> None:
    with pytest.raises(ValueError, match="unknown topics"):
        bus.subscribe("m", {"request.finised": print})
    with pytest.raises(ValueError):
        bus.subscribe("m", {})
    with pytest.raises(TypeError):
        bus.publish("request.finished")  # type: ignore[arg-type]


def test_close_drains_then_drops_later_events() -> None:
    bus = EventBus(SessionClock())
    got: list[str] = []
    bus.subscribe("m", {"request.finished": lambda e: (time.sleep(0.01), got.append(e.request_id))})
    for i in range(5):
        bus.publish(RequestFinished(str(i)))
    bus.close()
    bus.publish(RequestFinished("late"))
    assert got == ["0", "1", "2", "3", "4"]
    with pytest.raises(RuntimeError):
        bus.subscribe("n", {"request.finished": print})


# --- clock and cancellation -----------------------------------------------------------------------


def test_session_clock_starts_near_zero_and_never_goes_back() -> None:
    clock = SessionClock()
    first = clock.now()
    second = clock.now()
    assert 0 <= first <= second < 1


def test_cancel_flag_runs_callbacks_once() -> None:
    flag = CancelFlag()
    calls: list[str] = []
    flag.on_cancel(lambda: calls.append("early"))
    assert not flag.cancelled and not flag.wait(0.01)
    flag.cancel()
    flag.cancel()
    flag.on_cancel(lambda: calls.append("late"))
    assert flag.cancelled and flag.wait(0)
    assert calls == ["early", "late"]
