import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class AdbDevice:
    serial: str
    state: str
    details: str


Executor = Callable[[list[str], float], CommandResult]
BytesExecutor = Callable[[list[str], float], tuple[int, bytes, bytes]]


def _execute(args: list[str], timeout: float) -> CommandResult:
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _execute_bytes(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
    completed = subprocess.run(
        args,
        capture_output=True,
        timeout=timeout,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return completed.returncode, completed.stdout, completed.stderr


class AdbRunner:
    def __init__(
        self,
        adb_path: Path,
        execute: Executor = _execute,
        execute_bytes: BytesExecutor = _execute_bytes,
    ) -> None:
        self.adb_path = adb_path
        self._execute = execute
        self._execute_bytes = execute_bytes

    def _run(self, *args: str, timeout: float = 10) -> CommandResult:
        result = self._execute([str(self.adb_path), *args], timeout)
        if result.returncode != 0:
            message = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"ADB command failed: {message}")
        return result

    def list_devices(self) -> list[AdbDevice]:
        result = self._run("devices", "-l")
        devices: list[AdbDevice] = []
        for raw_line in result.stdout.splitlines()[1:]:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=2)
            state = parts[1] if len(parts) > 1 else "unknown"
            details = parts[2] if len(parts) > 2 else ""
            devices.append(AdbDevice(parts[0], state, details))
        return devices

    def connect(self, endpoint: str) -> CommandResult:
        return self._run("connect", endpoint, timeout=15)

    def wm_size(self, serial: str, timeout: float = 10) -> CommandResult:
        return self._run("-s", serial, "shell", "wm", "size", timeout=timeout)

    def tap(self, serial: str, x: int, y: int) -> None:
        self._run("-s", serial, "shell", "input", "tap", str(x), str(y))

    def swipe(
        self,
        serial: str,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None:
        self._run(
            "-s",
            serial,
            "shell",
            "input",
            "swipe",
            str(start_x),
            str(start_y),
            str(end_x),
            str(end_y),
            str(duration_ms),
        )

    def press_back(self, serial: str) -> None:
        self._run("-s", serial, "shell", "input", "keyevent", "4")

    def launch_clash_of_clans(self, serial: str) -> None:
        self._run(
            "-s",
            serial,
            "shell",
            "monkey",
            "-p",
            "com.supercell.clashofclans",
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )

    def screencap(self, serial: str, timeout: float = 10) -> bytes:
        returncode, stdout, stderr = self._execute_bytes(
            [str(self.adb_path), "-s", serial, "exec-out", "screencap", "-p"], timeout
        )
        if returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip()
            if not message:
                message = stdout.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ADB command failed: {message}")
        return stdout
