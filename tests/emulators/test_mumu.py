from collections.abc import Iterator
from contextlib import contextmanager
from subprocess import TimeoutExpired

from autococ.adb.gestures import GestureObserver
from autococ.adb.runner import AdbDevice, CommandResult
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter


class FakeGestures:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def pinch_in(
        self,
        serial: str,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None:
        del observer
        self.calls.append((serial, percent, steps))


class AuthorizedToken:
    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        del observation_generation
        yield True


class FakeRunner:
    def __init__(
        self,
        devices: list[AdbDevice] | None = None,
        responsive_endpoints: set[str] | None = None,
    ) -> None:
        self.connected: list[str] = []
        self.devices = devices or []
        self.responsive_endpoints = responsive_endpoints or set()

    def list_devices(self) -> list[AdbDevice]:
        return list(self.devices)

    def connect(self, endpoint: str) -> CommandResult:
        self.connected.append(endpoint)
        if endpoint in self.responsive_endpoints and all(
            device.serial != endpoint for device in self.devices
        ):
            self.devices.append(AdbDevice(endpoint, "device", "product:MuMu"))
        return CommandResult(0, f"connected to {endpoint}", "")


def test_discovery_marks_only_process_backed_online_endpoint_as_mumu() -> None:
    runner = FakeRunner(
        devices=[
            AdbDevice("phone-serial", "device", "product:phone"),
            AdbDevice("127.0.0.1:7555", "device", "product:MuMu"),
        ],
        responsive_endpoints={"127.0.0.1:7555"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [7555])

    assert adapter.discover() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
        DeviceCandidate("phone-serial", connected=True, source="adb"),
    ]
    assert runner.connected == ["127.0.0.1:7555"]


def test_unrelated_online_phone_does_not_suppress_process_probe() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("phone-serial", "device", "product:phone")],
        responsive_endpoints={"127.0.0.1:7555"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [7555])

    assert adapter.discover() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
        DeviceCandidate("phone-serial", connected=True, source="adb"),
    ]
    assert runner.connected == ["127.0.0.1:7555"]


def test_non_adb_mumu_listener_is_probed_but_rejected() -> None:
    runner = FakeRunner()
    adapter = MuMuAdapter(runner, port_provider=lambda: [16384])

    assert adapter.discover() == []
    assert runner.connected == ["127.0.0.1:16384"]


def test_manual_endpoint_has_precedence_and_is_deduplicated() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("127.0.0.1:16384", "device", "product:MuMu")],
        responsive_endpoints={"127.0.0.1:16384"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [16384])

    candidates = adapter.discover(manual_endpoint="127.0.0.1:16384")

    assert candidates == [
        DeviceCandidate("127.0.0.1:16384", connected=True, source="manual"),
    ]
    assert runner.connected == ["127.0.0.1:16384"]


def test_process_candidates_are_deduplicated_and_deterministically_ordered() -> None:
    runner = FakeRunner(
        responsive_endpoints={"127.0.0.1:7555", "127.0.0.1:16384"}
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [16384, 7555, 16384])

    assert adapter.discover() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process"),
    ]
    assert runner.connected == ["127.0.0.1:7555", "127.0.0.1:16384"]


def test_discover_online_returns_only_verified_connected_mumu_endpoints() -> None:
    runner = FakeRunner(
        devices=[
            AdbDevice("phone-serial", "device", "product:phone"),
            AdbDevice("127.0.0.1:9999", "offline", "product:MuMu"),
        ],
        responsive_endpoints={"127.0.0.1:7555", "127.0.0.1:16384"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [16384, 7555, 60982])

    assert adapter.discover_online() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process"),
    ]


def test_discover_online_prefers_only_a_process_verified_endpoint() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("phone-serial", "device", "product:phone")],
        responsive_endpoints={"127.0.0.1:7555", "127.0.0.1:16384"},
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [7555, 16384])

    assert adapter.discover_online("127.0.0.1:16384") == [
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process"),
        DeviceCandidate("127.0.0.1:7555", connected=True, source="process"),
    ]


def test_discover_online_rejects_a_persisted_generic_adb_endpoint() -> None:
    runner = FakeRunner(
        devices=[AdbDevice("phone-serial", "device", "product:phone")]
    )
    adapter = MuMuAdapter(runner, port_provider=lambda: [])

    assert adapter.discover_online("phone-serial") == []


def test_discover_online_skips_timed_out_listener_and_keeps_valid_endpoint() -> None:
    class TimeoutRunner(FakeRunner):
        def connect(self, endpoint: str) -> CommandResult:
            if endpoint == "127.0.0.1:7555":
                self.connected.append(endpoint)
                raise TimeoutExpired(["adb", "connect", endpoint], timeout=1.0)
            return super().connect(endpoint)

    runner = TimeoutRunner(responsive_endpoints={"127.0.0.1:16384"})
    adapter = MuMuAdapter(runner, port_provider=lambda: [7555, 16384])

    assert adapter.discover_online() == [
        DeviceCandidate("127.0.0.1:16384", connected=True, source="process")
    ]
    assert runner.connected == ["127.0.0.1:7555", "127.0.0.1:16384"]


def test_connect_shares_injected_gestures_between_sessions() -> None:
    runner = FakeRunner()
    gestures = FakeGestures()
    adapter = MuMuAdapter(runner, gestures=gestures)
    first = adapter.connect(DeviceCandidate("127.0.0.1:7555", True, "process"))
    second = adapter.connect(DeviceCandidate("127.0.0.1:16384", True, "process"))

    first.pinch_in(AuthorizedToken())
    second.pinch_in(AuthorizedToken(), percent=50, steps=5)

    assert gestures.calls == [
        ("127.0.0.1:7555", 80, 10),
        ("127.0.0.1:16384", 50, 5),
    ]
