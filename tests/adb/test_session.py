from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from threading import Event, Lock, Thread
from types import TracebackType

import pytest
from PIL import Image

from autococ.adb.gestures import GestureEvent, GestureObserver
from autococ.adb.runner import CommandResult
from autococ.adb.session import DeviceSession, ScreenSize
from autococ.controller import BotController, CancellationToken, CancelledError
from autococ.domain import BotMode
from autococ.events import BotState, EventBus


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

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        self.checkpoint()
        yield observation_generation is None


class BlockingCheckpoint:
    def __init__(self) -> None:
        self.reached = Event()
        self.release = Event()

    def checkpoint(self) -> None:
        self.reached.set()
        assert self.release.wait(timeout=1)

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        self.checkpoint()
        yield observation_generation is None


class GenerationToken(RecordingToken):
    def __init__(self, generations: list[int]) -> None:
        super().__init__([])
        self._generations = deque(generations)

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return self._generations.popleft()

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        generation = self.checkpoint_generation()
        yield observation_generation is None or generation == observation_generation


class LeaseBoundaryToken:
    """Expose a deterministic barrier after real token authorization."""

    def __init__(
        self,
        token: CancellationToken,
        authorized: Event,
        release: Event,
    ) -> None:
        self._token = token
        self._authorized = authorized
        self._release = release

    def checkpoint(self) -> None:
        self._token.checkpoint()

    def checkpoint_generation(self) -> int:
        generation = self._token.checkpoint_generation()
        self._authorized.set()
        assert self._release.wait(timeout=1)
        return generation

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        with self._token.input_dispatch_lease(
            observation_generation=observation_generation
        ) as authorized:
            self._authorized.set()
            assert self._release.wait(timeout=1)
            yield authorized


class SecondAcquireProbe:
    """A lock that reports whether a chosen acquire found its lock held."""

    def __init__(self, *, probe_attempt: int = 2) -> None:
        self._lock = Lock()
        self._attempt_guard = Lock()
        self._attempts = 0
        self._probe_attempt = probe_attempt
        self.probed = Event()
        self.found_locked: bool | None = None

    def __enter__(self) -> "SecondAcquireProbe":
        with self._attempt_guard:
            self._attempts += 1
            attempt = self._attempts
        if attempt == self._probe_attempt:
            acquired = self._lock.acquire(blocking=False)
            self.found_locked = not acquired
            self.probed.set()
            if not acquired:
                self._lock.acquire()
        else:
            self._lock.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self._lock.release()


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
        self.calls.append((serial, percent, steps))
        if observer is not None:
            observer(
                GestureEvent(
                    stage="attempt_completed",
                    serial=serial,
                    attempt=1,
                    elapsed_ms=12.0,
                )
            )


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


def test_pinch_uses_the_input_dispatch_lease_and_selected_serial() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)
    observed: list[GestureEvent] = []

    session.pinch_in(RecordingToken([]), observer=observed.append)

    assert gestures.calls == [("127.0.0.1:7555", 80, 10)]
    assert observed == [
        GestureEvent(
            stage="attempt_completed",
            serial="127.0.0.1:7555",
            attempt=1,
            elapsed_ms=12.0,
        )
    ]


def test_pre_cancelled_token_prevents_pinch() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)

    with pytest.raises(CancelledError):
        session.pinch_in(RecordingToken([], cancelled=True))

    assert gestures.calls == []


def test_revoked_session_prevents_pinch() -> None:
    gestures = FakeGestures()
    session = DeviceSession(FakeRunner(), "127.0.0.1:7555", gestures=gestures)
    session.revoke_input()

    with pytest.raises(RuntimeError, match="revoked"):
        session.pinch_in(RecordingToken([]))

    assert gestures.calls == []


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


def test_pause_cannot_take_effect_inside_an_authorized_dispatch_lease() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    controller = BotController(EventBus())
    authorization_reached = Event()
    release_authorization = Event()
    worker_release = Event()
    pause_done = Event()
    order: list[str] = []
    order_lock = Lock()
    probes: list[SecondAcquireProbe] = []
    dispatched: list[bool] = []
    original_tap = runner.tap

    def ordered_tap(serial: str, x: int, y: int) -> None:
        with order_lock:
            order.append("tap")
        original_tap(serial, x, y)

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        observation_generation = token.checkpoint_generation()
        probe = SecondAcquireProbe()
        token._generation_lock = probe
        probes.append(probe)
        boundary_token = LeaseBoundaryToken(
            token,
            authorization_reached,
            release_authorization,
        )
        dispatched.append(
            session.tap_observed(
                boundary_token,
                1,
                1,
                observation_generation=observation_generation,
            )
        )
        assert worker_release.wait(timeout=1)

    def pause() -> None:
        controller.pause()
        with order_lock:
            order.append("paused")
        pause_done.set()

    runner.tap = ordered_tap  # type: ignore[method-assign]
    pause_thread = Thread(target=pause)
    controller.start(BotMode.BUILDER_BASE, worker)
    try:
        assert authorization_reached.wait(timeout=1)
        pause_thread.start()
        assert probes[0].probed.wait(timeout=1)
        if probes[0].found_locked is False:
            assert pause_done.wait(timeout=1)
        release_authorization.set()
        assert pause_done.wait(timeout=1)
    finally:
        release_authorization.set()
        pause_thread.join(timeout=1)
        controller.resume()
        worker_release.set()
        controller.join(timeout=1)

    assert pause_thread.is_alive() is False
    assert probes[0].found_locked is True
    assert dispatched == [True]
    assert order == ["tap", "paused"]


def test_stop_does_not_wait_behind_pause_blocked_on_a_dispatch_lease() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    events = EventBus()
    controller = BotController(events)
    authorization_reached = Event()
    release_authorization = Event()
    pause_done = Event()
    stop_done = Event()
    generation_probe: list[SecondAcquireProbe] = []
    controller_probe = SecondAcquireProbe()

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        observation_generation = token.checkpoint_generation()
        probe = SecondAcquireProbe()
        token._generation_lock = probe
        generation_probe.append(probe)
        boundary_token = LeaseBoundaryToken(
            token,
            authorization_reached,
            release_authorization,
        )
        assert session.tap_observed(
            boundary_token,
            1,
            1,
            observation_generation=observation_generation,
        )
        token.checkpoint()

    def pause() -> None:
        controller.pause()
        pause_done.set()

    def stop() -> None:
        assert controller.stop() is True
        stop_done.set()

    controller.start(BotMode.BUILDER_BASE, worker)
    assert authorization_reached.wait(timeout=1)
    controller._lock = controller_probe
    pause_thread = Thread(target=pause)
    stop_thread = Thread(target=stop)
    pause_thread.start()
    assert generation_probe[0].probed.wait(timeout=1)
    stop_thread.start()
    try:
        assert controller_probe.probed.wait(timeout=1)
        if controller_probe.found_locked is True:
            release_authorization.set()
        assert stop_done.wait(timeout=1)
    finally:
        release_authorization.set()
        pause_thread.join(timeout=1)
        stop_thread.join(timeout=1)
        controller.join(timeout=1)

    assert pause_thread.is_alive() is False
    assert stop_thread.is_alive() is False
    assert controller_probe.found_locked is False
    assert pause_done.is_set()
    assert runner.input_calls == ["tap"]
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.STOPPING,
        BotState.IDLE,
    ]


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


def test_revocation_wins_between_generation_authorization_and_session_lease() -> None:
    runner = FakeRunner(png=png(1600, 900))
    session = DeviceSession(runner, "127.0.0.1:7555")
    session.frame_size()
    stopped = Event()
    resumed = Event()
    resumed.set()
    token = CancellationToken(stopped, resumed)
    observation_generation = token.checkpoint_generation()
    authorization_reached = Event()
    release_authorization = Event()
    boundary_token = LeaseBoundaryToken(
        token,
        authorization_reached,
        release_authorization,
    )
    errors: list[BaseException] = []

    def dispatch() -> None:
        try:
            session.tap_observed(
                boundary_token,
                1,
                1,
                observation_generation=observation_generation,
            )
        except BaseException as exc:
            errors.append(exc)

    input_thread = Thread(target=dispatch)
    input_thread.start()
    assert authorization_reached.wait(timeout=1)
    try:
        session.revoke_input()
    finally:
        release_authorization.set()
        input_thread.join(timeout=1)

    assert input_thread.is_alive() is False
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "revoked" in str(errors[0]).lower()
    assert runner.input_calls == []


def test_revocation_waits_for_an_inflight_authorized_input_lease() -> None:
    runner = FakeRunner(png=png(1600, 900))
    input_started = Event()
    release_input = Event()
    revoke_done = Event()
    errors: list[BaseException] = []
    probe = SecondAcquireProbe()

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
    session._input_authority = probe
    input_thread = Thread(target=dispatch)
    input_thread.start()
    assert input_started.wait(timeout=1)

    def revoke() -> None:
        session.revoke_input()
        revoke_done.set()

    revoke_thread = Thread(target=revoke)
    revoke_thread.start()
    try:
        assert probe.probed.wait(timeout=1)
        if probe.found_locked is False:
            assert revoke_done.wait(timeout=1)
    finally:
        release_input.set()
        input_thread.join(timeout=1)
        revoke_thread.join(timeout=1)

    assert errors == []
    assert input_thread.is_alive() is False
    assert revoke_thread.is_alive() is False
    assert probe.found_locked is True
    assert revoke_done.is_set()
    assert runner.input_calls == ["tap"]
    with pytest.raises(RuntimeError, match="revoked"):
        session.press_back(RecordingToken([]))
    assert runner.input_calls == ["tap"]
