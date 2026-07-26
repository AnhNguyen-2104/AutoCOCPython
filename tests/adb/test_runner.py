from pathlib import Path

import pytest

from autococ.adb.runner import AdbRunner, CommandResult


def test_typed_input_vectors_use_only_fixed_adb_commands(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        calls.append(args)
        assert timeout == 10
        return CommandResult(0, "", "")

    runner = AdbRunner(tmp_path / "adb.exe", execute=execute)

    runner.tap("127.0.0.1:16384", 12, 34)
    runner.swipe("127.0.0.1:16384", 1, 2, 3, 4, 250)
    runner.press_back("127.0.0.1:16384")
    runner.launch_clash_of_clans("127.0.0.1:16384")

    assert calls == [
        [str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "input", "tap", "12", "34"],
        [
            str(runner.adb_path),
            "-s",
            "127.0.0.1:16384",
            "shell",
            "input",
            "swipe",
            "1",
            "2",
            "3",
            "4",
            "250",
        ],
        [str(runner.adb_path), "-s", "127.0.0.1:16384", "shell", "input", "keyevent", "4"],
        [
            str(runner.adb_path),
            "-s",
            "127.0.0.1:16384",
            "shell",
            "monkey",
            "-p",
            "com.supercell.clashofclans",
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        ],
    ]
    assert not hasattr(runner, "shell")
    assert not hasattr(runner, "exec_out")


def test_list_devices_parses_serial_state_and_details() -> None:
    calls: list[list[str]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        calls.append(args)
        assert timeout == 10
        return CommandResult(
            returncode=0,
            stdout="List of devices attached\n127.0.0.1:7555\tdevice product:MuMu\n",
            stderr="",
        )

    runner = AdbRunner(Path("adb.exe"), execute=execute)

    assert [(item.serial, item.state, item.details) for item in runner.list_devices()] == [
        ("127.0.0.1:7555", "device", "product:MuMu")
    ]
    assert calls == [["adb.exe", "devices", "-l"]]


def test_connect_uses_longer_timeout() -> None:
    calls: list[tuple[list[str], float]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        calls.append((args, timeout))
        return CommandResult(0, "connected", "")

    result = AdbRunner(Path("adb.exe"), execute=execute).connect("127.0.0.1:7555")

    assert result.stdout == "connected"
    assert calls == [(["adb.exe", "connect", "127.0.0.1:7555"], 15)]


def test_wm_size_uses_read_only_call_vector_and_has_no_generic_shell() -> None:
    calls: list[tuple[list[str], float]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        calls.append((args, timeout))
        return CommandResult(0, "Physical size: 1600x900\n", "")

    runner = AdbRunner(Path("adb.exe"), execute=execute)

    result = runner.wm_size("127.0.0.1:7555", timeout=3)

    assert result.stdout == "Physical size: 1600x900\n"
    assert calls == [(["adb.exe", "-s", "127.0.0.1:7555", "shell", "wm", "size"], 3)]
    assert not hasattr(runner, "shell")


def test_runner_raises_with_adb_error_output() -> None:
    def execute(args: list[str], timeout: float) -> CommandResult:
        return CommandResult(1, "", "device offline\n")

    runner = AdbRunner(Path("adb.exe"), execute=execute)

    with pytest.raises(RuntimeError, match="ADB command failed: device offline"):
        runner.list_devices()


def test_screencap_uses_typed_read_only_command_and_has_no_generic_methods() -> None:
    calls: list[tuple[list[str], float]] = []

    def execute(args: list[str], timeout: float) -> CommandResult:
        raise AssertionError("text executor must not run for screencap")

    def execute_bytes(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
        calls.append((args, timeout))
        return 0, b"\x89PNG\r\n\x1a\npixels", b""

    runner = AdbRunner(Path("adb.exe"), execute=execute, execute_bytes=execute_bytes)

    assert runner.screencap("127.0.0.1:7555", timeout=4) == b"\x89PNG\r\n\x1a\npixels"
    assert calls == [
        (["adb.exe", "-s", "127.0.0.1:7555", "exec-out", "screencap", "-p"], 4)
    ]
    assert not hasattr(runner, "shell")
    assert not hasattr(runner, "exec_out")


def test_screencap_raises_with_binary_error_output() -> None:
    def execute_bytes(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
        return 1, b"", b"error: device offline\n"

    runner = AdbRunner(Path("adb.exe"), execute_bytes=execute_bytes)

    with pytest.raises(RuntimeError, match="error: device offline"):
        runner.screencap("127.0.0.1:7555")


def test_screencap_uses_stdout_when_stderr_is_empty() -> None:
    def execute_bytes(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
        return 1, b"error: device offline\n", b""

    runner = AdbRunner(Path("adb.exe"), execute_bytes=execute_bytes)

    with pytest.raises(RuntimeError, match="ADB command failed: error: device offline"):
        runner.screencap("127.0.0.1:7555")
