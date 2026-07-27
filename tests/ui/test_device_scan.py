from threading import Event
from time import monotonic

from autococ.emulators.mumu import DeviceCandidate
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult


def wait_for_result(
    coordinator: DeviceScanCoordinator,
    timeout: float = 1.0,
) -> DeviceScanResult:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = coordinator.poll()
        if result is not None:
            return result
        Event().wait(0.005)
    raise AssertionError("device scan result was not published before timeout")


def test_scan_runs_in_background_and_rejects_overlap() -> None:
    release = Event()
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        release.wait(timeout=1)
        finished.set()
        return [DeviceCandidate("127.0.0.1:7555", True, "process")]

    coordinator = DeviceScanCoordinator(scan)

    assert coordinator.start() is True
    assert coordinator.start() is False
    assert coordinator.active is True

    release.set()
    assert finished.wait(timeout=1)
    result = wait_for_result(coordinator)

    assert result is not None
    assert result.error is None
    assert result.candidates == (
        DeviceCandidate("127.0.0.1:7555", True, "process"),
    )
    assert coordinator.active is False


def test_completed_scan_can_be_started_again_for_periodic_verification() -> None:
    calls = 0

    def scan() -> list[DeviceCandidate]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [DeviceCandidate("127.0.0.1:7555", True, "process")]
        return []

    coordinator = DeviceScanCoordinator(scan)

    assert coordinator.start() is True
    assert wait_for_result(coordinator).candidates
    assert coordinator.start() is True
    assert wait_for_result(coordinator).candidates == ()
    assert calls == 2


def test_scan_captures_errors_without_raising_on_ui_thread() -> None:
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        try:
            raise RuntimeError("ADB unavailable")
        finally:
            finished.set()

    coordinator = DeviceScanCoordinator(scan)
    assert coordinator.start() is True
    assert finished.wait(timeout=1)

    result = wait_for_result(coordinator)

    assert result is not None
    assert isinstance(result.error, RuntimeError)
    assert str(result.error) == "ADB unavailable"
    assert result.candidates == ()


def test_close_discards_a_late_background_result() -> None:
    release = Event()
    finished = Event()

    def scan() -> list[DeviceCandidate]:
        release.wait(timeout=1)
        finished.set()
        return [DeviceCandidate("127.0.0.1:7555", True, "process")]

    coordinator = DeviceScanCoordinator(scan)
    assert coordinator.start() is True
    coordinator.close()
    release.set()
    assert finished.wait(timeout=1)

    assert coordinator.poll() is None
    assert coordinator.start() is False
