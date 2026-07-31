from collections.abc import Callable
from dataclasses import dataclass
from subprocess import TimeoutExpired

import psutil  # type: ignore[import-untyped]

from autococ.adb.gestures import UiautomatorGestureAdapter
from autococ.adb.runner import AdbRunner
from autococ.adb.session import DeviceSession, GestureInput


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
        *,
        gestures: GestureInput | None = None,
    ) -> None:
        self.runner = runner
        self._port_provider = port_provider
        self._gestures = gestures if gestures is not None else UiautomatorGestureAdapter()

    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        online = {
            device.serial
            for device in self.runner.list_devices()
            if device.state == "device"
        }
        process_endpoints: list[str] = []
        for port in sorted(set(self._port_provider())):
            endpoint = f"127.0.0.1:{port}"
            try:
                self.runner.connect(endpoint)
                refreshed = self.runner.list_devices()
            except (RuntimeError, TimeoutExpired):
                continue
            online.update(
                device.serial for device in refreshed if device.state == "device"
            )
            if any(
                device.serial == endpoint and device.state == "device"
                for device in refreshed
            ):
                process_endpoints.append(endpoint)

        candidates: list[DeviceCandidate] = []
        if manual_endpoint:
            candidates.append(
                DeviceCandidate(
                    endpoint=manual_endpoint,
                    connected=manual_endpoint in online,
                    source="manual",
                )
            )
        candidates.extend(
            DeviceCandidate(endpoint=endpoint, connected=True, source="process")
            for endpoint in process_endpoints
            if endpoint != manual_endpoint
        )
        process_endpoint_set = set(process_endpoints)
        candidates.extend(
            DeviceCandidate(endpoint=endpoint, connected=True, source="adb")
            for endpoint in sorted(online)
            if endpoint != manual_endpoint and endpoint not in process_endpoint_set
        )
        return candidates

    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]:
        candidates = [
            candidate
            for candidate in self.discover()
            if candidate.connected and candidate.source == "process"
        ]
        if preferred_endpoint is not None:
            candidates.sort(key=lambda candidate: candidate.endpoint != preferred_endpoint)
        return candidates

    def connect(self, candidate: DeviceCandidate) -> DeviceSession:
        if not candidate.connected:
            self.runner.connect(candidate.endpoint)
        return DeviceSession(self.runner, candidate.endpoint, gestures=self._gestures)


def select_mumu_candidate(candidates: list[DeviceCandidate]) -> DeviceCandidate:
    manual_candidates = [
        candidate for candidate in candidates if candidate.source == "manual"
    ]
    if len(manual_candidates) == 1:
        return manual_candidates[0]
    if len(manual_candidates) > 1:
        raise RuntimeError(
            "Có nhiều endpoint ADB thủ công; hãy chỉ cấu hình một endpoint MuMuPlayer."
        )

    process_candidates = [
        candidate for candidate in candidates if candidate.source == "process"
    ]
    if len(process_candidates) == 1:
        return process_candidates[0]
    if process_candidates:
        raise RuntimeError(
            "Có nhiều thiết bị MuMuPlayer khả dĩ; "
            "hãy cấu hình một endpoint ADB thủ công."
        )
    raise RuntimeError(
        "Không thể xác định thiết bị MuMuPlayer; "
        "hãy cấu hình endpoint ADB thủ công dạng host:port."
    )
