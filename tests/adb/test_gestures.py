import pytest

from autococ.adb.gestures import GestureError, UiautomatorGestureAdapter


class FakeDevice:
    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.calls: list[tuple[int, int]] = []

    def pinch_in(self, percent: int, steps: int) -> object:
        self.calls.append((percent, steps))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("u2 failed")
        return True


def test_pinch_uses_exact_sample_tool_defaults_and_selected_serial() -> None:
    devices = {"127.0.0.1:16384": FakeDevice()}
    connected: list[str] = []
    adapter = UiautomatorGestureAdapter(
        connector=lambda serial: connected.append(serial) or devices[serial],
        clock=lambda: 10.0,
    )

    adapter.pinch_in("127.0.0.1:16384")

    assert connected == ["127.0.0.1:16384"]
    assert devices["127.0.0.1:16384"].calls == [(80, 10)]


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
    devices = iter((FakeDevice(failures=1), FakeDevice()))
    adapter = UiautomatorGestureAdapter(
        connector=lambda _serial: next(devices),
        clock=lambda: 0.0,
    )

    adapter.pinch_in("serial")


def test_second_failure_is_wrapped_with_serial_and_no_third_attempt() -> None:
    calls: list[str] = []

    def connect(serial: str) -> FakeDevice:
        calls.append(serial)
        return FakeDevice(failures=1)

    adapter = UiautomatorGestureAdapter(connector=connect, clock=lambda: 0.0)
    with pytest.raises(GestureError, match="serial"):
        adapter.pinch_in("serial")
    assert calls == ["serial", "serial"]
