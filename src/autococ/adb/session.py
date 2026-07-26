import re
from dataclasses import dataclass
from typing import Protocol

from autococ.adb.runner import CommandResult


class SessionRunner(Protocol):
    def shell(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> CommandResult: ...

    def exec_out(
        self,
        serial: str,
        *args: str,
        timeout: float = 10,
    ) -> bytes: ...


@dataclass(frozen=True, slots=True)
class ScreenSize:
    width: int
    height: int


class DeviceSession:
    def __init__(self, runner: SessionRunner, serial: str) -> None:
        self.runner = runner
        self.serial = serial

    def screen_size(self) -> ScreenSize:
        result = self.runner.shell(self.serial, "wm", "size")
        match = re.search(r"Physical size:\s*(\d+)x(\d+)", result.stdout)
        if match is None:
            raise RuntimeError(f"Unable to parse screen size: {result.stdout!r}")
        return ScreenSize(int(match.group(1)), int(match.group(2)))

    def capture_png(self) -> bytes:
        data = self.runner.exec_out(self.serial, "screencap", "-p")
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ADB screencap did not return PNG data")
        return data
