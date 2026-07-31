from dataclasses import FrozenInstanceError
from importlib.metadata import version

import pytest
from uiautomator2 import Device, UiObject  # type: ignore[import-untyped]

import autococ.adb.gestures as gestures_module
from autococ.adb.gestures import GestureError, UiautomatorGestureAdapter


class FakeGestureObject:
    def __init__(self, failures: int = 0, *, result: object = True) -> None:
        self.failures = failures
        self.result = result
        self.calls: list[tuple[int, int]] = []

    def pinch_in(self, *, percent: int, steps: int) -> object:
        self.calls.append((percent, steps))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("u2 failed")
        return self.result


class FakeDevice:
    """Mirror uiautomator2.Device: callable, with no direct pinch_in method."""

    def __init__(self, gesture: FakeGestureObject | None = None) -> None:
        self.gesture = gesture or FakeGestureObject()
        self.selector_calls = 0

    def __call__(self) -> FakeGestureObject:
        self.selector_calls += 1
        return self.gesture


def test_gesture_event_is_an_immutable_structured_diagnostic() -> None:
    event_type = getattr(gestures_module, "GestureEvent", None)

    assert event_type is not None
    event = event_type(
        stage="attempt_completed",
        serial="127.0.0.1:16384",
        attempt=1,
        elapsed_ms=25.0,
    )
    assert event.stage == "attempt_completed"
    assert event.serial == "127.0.0.1:16384"
    assert event.attempt == 1
    assert event.elapsed_ms == 25.0
    with pytest.raises(FrozenInstanceError):
        event.attempt = 2


def test_pinch_uses_exact_sample_tool_defaults_and_selected_serial() -> None:
    devices = {"127.0.0.1:16384": FakeDevice()}
    connected: list[str] = []
    observed: list[gestures_module.GestureEvent] = []
    times = iter((1.0, 1.0, 1.025, 1.05))
    adapter = UiautomatorGestureAdapter(
        connector=lambda serial: connected.append(serial) or devices[serial],
        clock=lambda: next(times),
    )

    adapter.pinch_in("127.0.0.1:16384", observer=observed.append)

    assert connected == ["127.0.0.1:16384"]
    assert devices["127.0.0.1:16384"].selector_calls == 1
    assert devices["127.0.0.1:16384"].gesture.calls == [(80, 10)]
    assert [event.stage for event in observed] == [
        "attempt_starting",
        "connection_starting",
        "connection_completed",
        "attempt_completed",
    ]
    assert [event.serial for event in observed] == ["127.0.0.1:16384"] * 4
    assert [event.attempt for event in observed] == [1, 1, 1, 1]
    assert observed[2].elapsed_ms == pytest.approx(25.0)
    assert observed[3].elapsed_ms == pytest.approx(50.0)


def test_locked_uiautomator2_exposes_pinch_on_ui_object_not_device() -> None:
    assert version("uiautomator2") == "3.7.0"
    assert callable(Device.__call__)
    assert not hasattr(Device, "pinch_in")
    assert hasattr(UiObject, "pinch_in")


def test_connection_is_reused_until_1800_seconds_then_replaced() -> None:
    now = [0.0]
    created: list[FakeDevice] = []

    def connect(_serial: str) -> FakeDevice:
        device = FakeDevice()
        created.append(device)
        return device

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: now[0])
    adapter.pinch_in("serial")
    now[0] = 1_799.0
    adapter.pinch_in("serial")
    now[0] = 1_800.0
    adapter.pinch_in("serial")

    assert len(created) == 2


def test_failed_pinch_discards_connection_and_retries_once() -> None:
    devices = iter(
        (FakeDevice(FakeGestureObject(failures=1)), FakeDevice())
    )
    observed: list[gestures_module.GestureEvent] = []
    times = iter((1.0, 1.0, 1.01, 1.02, 2.0, 2.0, 2.03, 2.05))
    adapter = UiautomatorGestureAdapter(
        connector=lambda _serial: next(devices),
        clock=lambda: next(times),
    )

    adapter.pinch_in("serial", observer=observed.append)

    assert [event.stage for event in observed] == [
        "attempt_starting",
        "connection_starting",
        "connection_completed",
        "attempt_failed",
        "attempt_starting",
        "connection_starting",
        "connection_completed",
        "attempt_completed",
    ]
    assert [event.attempt for event in observed] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert observed[3].elapsed_ms == pytest.approx(20.0)
    assert observed[7].elapsed_ms == pytest.approx(50.0)


def test_second_failure_is_wrapped_with_serial_and_no_third_attempt() -> None:
    calls: list[str] = []
    observed: list[gestures_module.GestureEvent] = []

    def connect(serial: str) -> FakeDevice:
        calls.append(serial)
        return FakeDevice(FakeGestureObject(failures=1))

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: 0.0)
    with pytest.raises(GestureError, match="serial"):
        adapter.pinch_in("serial", observer=observed.append)
    assert calls == ["serial", "serial"]
    assert [
        (event.stage, event.attempt)
        for event in observed
        if event.stage == "attempt_failed"
    ] == [("attempt_failed", 1), ("attempt_failed", 2)]


def test_connector_failure_emits_bounded_attempt_diagnostics_without_completion() -> None:
    observed: list[gestures_module.GestureEvent] = []
    times = iter((1.0, 1.0, 1.02, 2.0, 2.0, 2.04))

    def fail_connect(_serial: str) -> FakeDevice:
        raise RuntimeError("native connector trace must stay internal")

    adapter = UiautomatorGestureAdapter(
        connector=fail_connect,
        clock=lambda: next(times),
    )

    with pytest.raises(GestureError, match="serial"):
        adapter.pinch_in("serial", observer=observed.append)

    assert [event.stage for event in observed] == [
        "attempt_starting",
        "connection_starting",
        "attempt_failed",
        "attempt_starting",
        "connection_starting",
        "attempt_failed",
    ]
    assert [event.attempt for event in observed] == [1, 1, 1, 2, 2, 2]
    assert observed[2].elapsed_ms == pytest.approx(20.0)
    assert observed[5].elapsed_ms == pytest.approx(40.0)
    assert all(not hasattr(event, "error") for event in observed)


def test_explicit_false_pinch_result_discards_connection_and_retries_once() -> None:
    created = iter(
        (
            FakeDevice(FakeGestureObject(result=False)),
            FakeDevice(FakeGestureObject()),
        )
    )
    connections: list[str] = []
    observed: list[gestures_module.GestureEvent] = []

    def connect(serial: str) -> FakeDevice:
        connections.append(serial)
        return next(created)

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: 0.0)

    adapter.pinch_in("serial", observer=observed.append)

    assert connections == ["serial", "serial"]
    assert [
        (event.stage, event.attempt)
        for event in observed
        if event.stage in ("attempt_failed", "attempt_completed")
    ] == [("attempt_failed", 1), ("attempt_completed", 2)]
