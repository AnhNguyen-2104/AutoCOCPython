from collections.abc import Callable
from dataclasses import dataclass

import psutil  # type: ignore[import-untyped]

from autococ.adb.runner import AdbRunner
from autococ.adb.session import DeviceSession


@dataclass(frozen=True, slots=True)
class DeviceCandidate:
    endpoint: str
    connected: bool
    source: str


PortProvider = Callable[[], list[int]]


def mumu_listening_ports() -> list[int]:
    process_names: dict[int, str] = {}
    for process in psutil.process_iter(["pid", "name"]):
        name = (process.info["name"] or "").lower()
        if "mumu" in name or "nemu" in name:
            process_names[int(process.info["pid"])] = name
    ports = {
        connection.laddr.port
        for connection in psutil.net_connections(kind="tcp")
        if connection.status == psutil.CONN_LISTEN
        and connection.pid in process_names
        and connection.laddr.ip in {"127.0.0.1", "0.0.0.0", "::"}
    }
    return sorted(ports)


class MuMuAdapter:
    def __init__(
        self,
        runner: AdbRunner,
        port_provider: PortProvider = mumu_listening_ports,
    ) -> None:
        self.runner = runner
        self._port_provider = port_provider

    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        candidates: dict[str, DeviceCandidate] = {}
        for device in self.runner.list_devices():
            if device.state == "device":
                candidates[device.serial] = DeviceCandidate(
                    endpoint=device.serial,
                    connected=True,
                    source="adb",
                )
        if manual_endpoint and manual_endpoint not in candidates:
            candidates[manual_endpoint] = DeviceCandidate(
                endpoint=manual_endpoint,
                connected=False,
                source="manual",
            )
        if not candidates:
            for port in self._port_provider():
                endpoint = f"127.0.0.1:{port}"
                candidates[endpoint] = DeviceCandidate(
                    endpoint=endpoint,
                    connected=False,
                    source="process",
                )
        return list(candidates.values())

    def mumu_endpoints(self) -> set[str]:
        return {f"127.0.0.1:{port}" for port in self._port_provider()}

    def connect(self, candidate: DeviceCandidate) -> DeviceSession:
        if not candidate.connected:
            self.runner.connect(candidate.endpoint)
        return DeviceSession(self.runner, candidate.endpoint)
