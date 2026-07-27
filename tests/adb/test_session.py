from collections import deque
from io import BytesIO
from threading import Event, Thread

import pytest
from PIL import Image

from autococ.adb.runner import CommandResult
from autococ.adb.session import DeviceSession, ScreenSize
from autococ.controller import CancelledError


def png(width: int, height: int) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


class RecordingToken:
    def __init__(self, events: list[str], *, cancelled: bool = False) -> None:
        self.events = events
        self.cancelled = cancelled

    def checkpoint(self) -> None:
        self.events.append("checkpoint")
        if self.cancelled:
            raise CancelledError


class BlockingCheckpoint:
    def __init__(self) -> None:
        self.reached = Event()
        self.release = Event()

    def checkpoint(self) -> None:
        self.reached.set()
        assert self.release.wait(timeout=1)


class GenerationToken(RecordingToken):
    def __init__(self, generations: list[int]) -> None:
        super().__init__([])
        self._generations = deque(generations)

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return self._generations.popleft()


class FakeRunner:
    def __init__(
        self,
        *,
        screen_size: str = "Physical size: 1600x900\n",
        png: bytes = b"\x89PNG\r\n\x1a\nfixture",
    ) -> None:
        self.screen_size = screen_size
        self.png = png
        self.input_calls: list[str] = []
        self.events: list[str] = []

    def wm_size(self, serial: str, timeout: float = 10) -> CommandResult:
        assert serial == "127.0.0.1:7555"
        assert timeout == 10
        return CommandResult(0, self.screen_size, "")

    def screencap(self, serial: str, timeout: float = 10) -> bytes:
        assert serial == "127.0.0.1:7555"
        assert timeout == 10
        return self.png

    def tap(self, serial: str, x: int, y: int) -> None:
        assert serial == "127.0.0.1:7555"
        self.input_calls.append("tap")
        self.events.append("tap")

    def swipe(
        self,
        serial: str,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None:
        assert serial == "127.0.0.1:7555"
        self.input_calls.append("swipe")
        self.events.append("swipe")

    def press_back(self, serial: str) -> None:
        assert serial == "127.0.0.1:7555"
        self.input_calls.append("press_back")
        self.events.append("press_back")

    def launch_clash_of_clans(self, serial: str) -> None:
        assert serial == "127.0.0.1:7555"
        self.input_calls.append("launch_clash_of_clans")
        self.events.append("launch_clash_of_clans")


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


def test_frame_size_uses_decoded_landscape_png_dimensions() -> None:
    session = DeviceSession(
        FakeRunner(screen_size="Physical size: 900x1600\n", png=png(1600, 900)),
        "127.0.0.1:7555",
    )

    assert session.frame_size() == ScreenSize(width=1600, height=900)


def test_truncated_png_with_valid_signature_and_ihdr_cannot_enable_input() -> None:
    runner = FakeRunner(png=png(1600, 900)[:41])
    session = DeviceSession(runner, "127.0.0.1:7555")

    with pytest.raises(RuntimeError, match="Unable to decode PNG frame dimensions"):
        session.frame_size()
    with pytest.raises(RuntimeError, match="Unable to decode PNG frame dimensions"):
        session.tap(RecordingToken([]), 1, 1)

    assert runner.input_calls == []


def test_input_validation_uses_the_latest_successful_frame_size() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    runner.png = b"not a PNG"

    session.tap(RecordingToken([]), 1599, 899)

    assert runner.input_calls == ["tap"]


def test_pre_cancelled_token_prevents_input() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    token = RecordingToken([], cancelled=True)

    with pytest.raises(CancelledError):
        session.tap(token, 1, 1)

    assert runner.input_calls == []


def test_tap_rejects_coordinates_observed_before_a_pause_generation_change() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()

    dispatched = session.tap_observed(
        GenerationToken([2]),
        1,
        1,
        observation_generation=1,
    )

    assert dispatched is False
    assert runner.input_calls == []


@pytest.mark.parametrize("x, y", [(-1, 0), (0, -1), (1600, 0), (0, 900)])
def test_tap_rejects_out_of_bounds_points_without_input(x: int, y: int) -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")

    with pytest.raises(ValueError, match="outside frame"):
        session.tap(RecordingToken([]), x, y)

    assert runner.input_calls == []


@pytest.mark.parametrize("duration_ms", [49, 2001])
def test_swipe_rejects_unsafe_duration_without_input(duration_ms: int) -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")

    with pytest.raises(ValueError, match="duration"):
        session.swipe(RecordingToken([]), 0, 0, 1, 1, duration_ms)

    assert runner.input_calls == []


def test_swipe_rejects_an_out_of_bounds_endpoint_without_input() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")

    with pytest.raises(ValueError, match="outside frame"):
        session.swipe(RecordingToken([]), 0, 0, 1600, 899, 50)

    assert runner.input_calls == []


def test_valid_input_checkpoints_immediately_before_each_runner_call() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    token = RecordingToken(runner.events)

    session.tap(token, 1, 1)
    session.swipe(token, 1, 1, 2, 2, 50)
    session.press_back(token)
    session.launch_clash_of_clans(token)

    assert runner.events == [
        "checkpoint",
        "tap",
        "checkpoint",
        "swipe",
        "checkpoint",
        "press_back",
        "checkpoint",
        "launch_clash_of_clans",
    ]


@pytest.mark.parametrize(
    "input_name",
    ["tap", "swipe", "press_back", "launch_clash_of_clans"],
)
def test_revocation_wins_after_checkpoint_before_input_dispatch(
    input_name: str,
) -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    token = BlockingCheckpoint()
    errors: list[BaseException] = []

    def dispatch() -> None:
        try:
            if input_name == "tap":
                session.tap(token, 1, 1)
            elif input_name == "swipe":
                session.swipe(token, 1, 1, 2, 2, 50)
            elif input_name == "press_back":
                session.press_back(token)
            else:
                session.launch_clash_of_clans(token)
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=dispatch)
    thread.start()
    assert token.reached.wait(timeout=1)
    try:
        session.revoke_input()
        session.revoke_input()
    finally:
        token.release.set()
        thread.join(timeout=1)

    assert thread.is_alive() is False
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "revoked" in str(errors[0]).lower()
    assert runner.input_calls == []


def test_revocation_seals_without_waiting_for_linearized_input() -> None:
    runner = FakeRunner(png=png(1600, 900))
    input_started = Event()
    release_input = Event()
    errors: list[BaseException] = []

    def blocking_tap(serial: str, x: int, y: int) -> None:
        input_started.set()
        assert release_input.wait(timeout=1)
        FakeRunner.tap(runner, serial, x, y)

    def dispatch() -> None:
        try:
            session.tap(RecordingToken([]), 1, 1)
        except BaseException as exc:
            errors.append(exc)

    runner.tap = blocking_tap  # type: ignore[method-assign]
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    input_thread = Thread(target=dispatch)
    input_thread.start()
    assert input_started.wait(timeout=1)

    try:
        session.revoke_input()
        assert input_thread.is_alive() is True
        with pytest.raises(RuntimeError, match="revoked"):
            session.press_back(RecordingToken([]))
        assert runner.input_calls == []
    finally:
        release_input.set()
        input_thread.join(timeout=1)

    assert errors == []
    assert input_thread.is_alive() is False
    assert runner.input_calls == ["tap"]
    with pytest.raises(RuntimeError, match="revoked"):
        session.press_back(RecordingToken([]))
    assert runner.input_calls == ["tap"]
