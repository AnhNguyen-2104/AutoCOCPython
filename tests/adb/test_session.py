import pytest

from autococ.adb.runner import CommandResult
from autococ.adb.session import DeviceSession, ScreenSize


class FakeRunner:
    def __init__(
        self,
        *,
        screen_size: str = "Physical size: 1600x900\n",
        png: bytes = b"\x89PNG\r\n\x1a\nfixture",
    ) -> None:
        self.screen_size = screen_size
        self.png = png

    def shell(self, serial: str, *args: str, timeout: float = 10) -> CommandResult:
        assert serial == "127.0.0.1:7555"
        assert args == ("wm", "size")
        assert timeout == 10
        return CommandResult(0, self.screen_size, "")

    def exec_out(self, serial: str, *args: str, timeout: float = 10) -> bytes:
        assert serial == "127.0.0.1:7555"
        assert args == ("screencap", "-p")
        assert timeout == 10
        return self.png


def test_session_reads_size_and_validates_png() -> None:
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555")

    assert session.screen_size() == ScreenSize(width=1600, height=900)
    assert session.capture_png().startswith(b"\x89PNG")


def test_session_rejects_unparseable_screen_size() -> None:
    session = DeviceSession(FakeRunner(screen_size="Override size: 1600x900\n"), "127.0.0.1:7555")

    with pytest.raises(RuntimeError, match="Unable to parse screen size"):
        session.screen_size()


def test_session_rejects_non_png_capture() -> None:
    session = DeviceSession(FakeRunner(png=b"not a PNG"), "127.0.0.1:7555")

    with pytest.raises(RuntimeError, match="did not return PNG data"):
        session.capture_png()
