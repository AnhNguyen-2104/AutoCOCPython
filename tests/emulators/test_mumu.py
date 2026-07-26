from autococ.adb.runner import AdbDevice, CommandResult
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter


class FakeRunner:
    def __init__(self) -> None:
        self.connected: list[str] = []

    def list_devices(self) -> list[AdbDevice]:
        return [AdbDevice("127.0.0.1:7555", "device", "product:MuMu")]

    def connect(self, endpoint: str) -> CommandResult:
        self.connected.append(endpoint)
        return CommandResult(0, f"connected to {endpoint}", "")


def test_discovery_prefers_online_adb_device() -> None:
    adapter = MuMuAdapter(FakeRunner(), port_provider=lambda: [16384])

    assert adapter.discover() == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="adb")
    ]


def test_manual_endpoint_is_preserved_and_deduplicated() -> None:
    adapter = MuMuAdapter(FakeRunner(), port_provider=lambda: [7555, 16384])

    candidates = adapter.discover(manual_endpoint="127.0.0.1:16384")

    assert candidates == [
        DeviceCandidate("127.0.0.1:7555", connected=True, source="adb"),
        DeviceCandidate("127.0.0.1:16384", connected=False, source="manual"),
    ]


def test_mumu_endpoints_come_from_the_injected_process_port_provider() -> None:
    adapter = MuMuAdapter(FakeRunner(), port_provider=lambda: [7555, 16384])

    assert adapter.mumu_endpoints() == {"127.0.0.1:7555", "127.0.0.1:16384"}
