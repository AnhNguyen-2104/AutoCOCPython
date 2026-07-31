import inspect
import time
from threading import Event, Lock, Thread, settrace
from types import FrameType
from unittest.mock import patch

import pytest

from autococ.controller import BotController, CancellationToken, CancelledError
from autococ.domain import BotMode
from autococ.events import BotEvent, BotState, EventBus


def test_controller_runs_worker_and_returns_to_idle() -> None:
    events = EventBus()
    controller = BotController(events)
    observed: list[BotMode] = []

    def worker(mode: BotMode, token: CancellationToken) -> None:
        token.checkpoint()
        observed.append(mode)

    controller.start(BotMode.MAIN_VILLAGE, worker)
    controller.join(timeout=1)

    assert observed == [BotMode.MAIN_VILLAGE]
    assert controller.state is BotState.IDLE
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.IDLE,
    ]


def test_worker_exception_leaves_controller_in_terminal_error_state() -> None:
    events = EventBus()
    controller = BotController(events)

    def worker(mode: BotMode, token: CancellationToken) -> None:
        raise RuntimeError("capture failed")

    controller.start(BotMode.MAIN_VILLAGE, worker)
    controller.join(timeout=1)

    assert controller.state is BotState.ERROR
    assert [(event.state, event.message) for event in events.drain()] == [
        (BotState.RUNNING, "Started main_village"),
        (BotState.ERROR, "capture failed"),
    ]


def test_controller_publishes_complete_deployment_safety_cause_without_truncation() -> None:
    events = EventBus()
    controller = BotController(events)
    error = (
        "Validated deployment could not be executed: "
        "Missing or low-confidence deployment icon: dragon.png"
    )

    def worker(mode: BotMode, token: CancellationToken) -> None:
        raise RuntimeError(error)

    controller.start(BotMode.MAIN_VILLAGE, worker)
    controller.join(timeout=1)

    terminal = events.drain()[-1]
    assert terminal.state is BotState.ERROR
    assert terminal.message == error


def test_stop_recovers_a_controller_after_worker_error() -> None:
    events = EventBus()
    controller = BotController(events)

    def worker(mode: BotMode, token: CancellationToken) -> None:
        raise RuntimeError("capture failed")

    controller.start(BotMode.MAIN_VILLAGE, worker)
    controller.join(timeout=1)

    assert controller.state is BotState.ERROR
    assert controller.stop() is True
    assert controller.state is BotState.IDLE
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.ERROR,
        BotState.IDLE,
    ]


def test_start_publishes_running_before_the_worker_thread_can_run() -> None:
    class DeferredThread:
        def __init__(self, *, target: object, name: str, daemon: bool) -> None:
            self.target = target
            self.name = name
            self.daemon = daemon

        def start(self) -> None:
            return

        def join(self, timeout: float | None = None) -> None:
            del timeout

    events = EventBus()
    controller = BotController(events)

    with patch("autococ.controller.Thread", DeferredThread):
        controller.start(BotMode.MAIN_VILLAGE, lambda _mode, _token: None)

        assert controller.state is BotState.RUNNING
        with pytest.raises(RuntimeError, match="already running"):
            controller.start(BotMode.MAIN_VILLAGE, lambda _mode, _token: None)

    assert [(event.state, event.message) for event in events.drain()] == [
        (BotState.RUNNING, "Started main_village"),
    ]


def test_controller_can_start_a_new_worker_after_error_thread_is_cleared() -> None:
    events = EventBus()
    controller = BotController(events)
    completed: list[BotMode] = []

    def failing_worker(mode: BotMode, token: CancellationToken) -> None:
        raise RuntimeError("first failed")

    controller.start(BotMode.MAIN_VILLAGE, failing_worker)
    controller.join(timeout=1)
    assert controller.state is BotState.ERROR

    def succeeding_worker(mode: BotMode, token: CancellationToken) -> None:
        completed.append(mode)

    controller.start(BotMode.BUILDER_BASE, succeeding_worker)
    controller.join(timeout=1)

    assert completed == [BotMode.BUILDER_BASE]
    assert controller.state is BotState.IDLE
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.ERROR,
        BotState.RUNNING,
        BotState.IDLE,
    ]


def test_pause_blocks_until_resume() -> None:
    events = EventBus()
    controller = BotController(events)
    reached: list[str] = []
    paused = Event()
    original_publish = events.publish

    def publish(event: BotEvent) -> None:
        original_publish(event)
        if event.state is BotState.PAUSED:
            paused.set()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        reached.append(mode.value)
        token.checkpoint()
        reached.append("resumed")

    with patch.object(events, "publish", side_effect=publish):
        controller.pause()
        controller.start(BotMode.BUILDER_BASE, worker)
        assert paused.wait(timeout=1)
        assert controller.state is BotState.PAUSED
        assert reached == []

        controller.resume()
        controller.join(timeout=1)

    assert reached == [BotMode.BUILDER_BASE.value, "resumed"]
    assert [event.state for event in events.drain()] == [
        BotState.PAUSED,
        BotState.RUNNING,
        BotState.IDLE,
    ]


def test_pause_advances_the_observation_generation_before_resume() -> None:
    controller = BotController(EventBus())
    first_observation = Event()
    continue_worker = Event()
    generations: list[int] = []

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        generations.append(token.checkpoint_generation())
        first_observation.set()
        assert continue_worker.wait(timeout=1)
        generations.append(token.checkpoint_generation())

    controller.start(BotMode.BUILDER_BASE, worker)
    assert first_observation.wait(timeout=1)
    controller.pause()
    continue_worker.set()
    time.sleep(0.02)
    assert generations == [0]

    controller.resume()
    controller.join(timeout=1)

    assert generations == [0, 1]


def test_stop_remains_cooperative_during_an_input_dispatch_lease() -> None:
    events = EventBus()
    controller = BotController(events)
    lease_acquired = Event()
    release_lease = Event()
    cancellation_observed = Event()
    authorizations: list[bool] = []

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        with token.input_dispatch_lease() as authorized:
            authorizations.append(authorized)
            lease_acquired.set()
            assert release_lease.wait(timeout=1)
        try:
            token.checkpoint()
        except CancelledError:
            cancellation_observed.set()
            raise

    controller.start(BotMode.BUILDER_BASE, worker)
    try:
        assert lease_acquired.wait(timeout=1)
        assert controller.stop() is True
    finally:
        release_lease.set()
        controller.join(timeout=1)

    assert authorizations == [True]
    assert cancellation_observed.is_set()
    assert controller.state is BotState.IDLE
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.STOPPING,
        BotState.IDLE,
    ]


def test_stop_when_idle_leaves_controller_idle() -> None:
    events = EventBus()
    controller = BotController(events)

    controller.stop()

    assert controller.state is BotState.IDLE
    assert events.drain() == []


def test_starting_while_paused_remains_paused_until_resume() -> None:
    events = EventBus()
    controller = BotController(events)
    invoked = Event()
    paused = Event()
    original_publish = events.publish

    def publish(event: BotEvent) -> None:
        original_publish(event)
        if event.state is BotState.PAUSED:
            paused.set()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        invoked.set()
        token.checkpoint()

    with patch.object(events, "publish", side_effect=publish):
        controller.pause()
        controller.start(BotMode.MAIN_VILLAGE, worker)
        assert paused.wait(timeout=1)
        assert controller.state is BotState.PAUSED
        assert not invoked.is_set()

        controller.resume()
        controller.join(timeout=1)

    assert invoked.is_set()


def test_concurrent_starts_launch_only_one_worker() -> None:
    events = EventBus()
    controller = BotController(events)
    allow_worker_exit = Event()
    first_bot_start = Event()
    allow_first_bot_start = Event()
    start_count_lock = Lock()
    bot_start_count = 0
    outcomes: list[str] = []
    errors: list[RuntimeError] = []
    original_start = Thread.start

    def worker(mode: BotMode, token: CancellationToken) -> None:
        allow_worker_exit.wait(timeout=1)

    def delayed_start(thread: Thread) -> None:
        nonlocal bot_start_count
        if thread.name == "autococ-bot":
            with start_count_lock:
                bot_start_count += 1
                is_first_bot_start = bot_start_count == 1
            if is_first_bot_start:
                first_bot_start.set()
                assert allow_first_bot_start.wait(timeout=1)
        original_start(thread)

    def start_worker() -> None:
        try:
            controller.start(BotMode.MAIN_VILLAGE, worker)
            outcomes.append("started")
        except RuntimeError as error:
            errors.append(error)

    with patch("autococ.controller.Thread.start", autospec=True, side_effect=delayed_start):
        first = Thread(target=start_worker)
        second = Thread(target=start_worker)
        first.start()
        assert first_bot_start.wait(timeout=1)
        second.start()
        time.sleep(0.05)
        allow_first_bot_start.set()
        first.join(timeout=1)
        second.join(timeout=1)

    allow_worker_exit.set()
    controller.join(timeout=1)

    assert outcomes == ["started"]
    assert len(errors) == 1


def test_stop_before_preflight_checkpoint_prevents_worker_invocation() -> None:
    events = EventBus()
    controller = BotController(events)
    before_preflight = Event()
    allow_preflight = Event()
    invoked = Event()
    source_lines, first_line = inspect.getsourcelines(BotController.start)
    preflight_line = first_line + next(
        index for index, line in enumerate(source_lines) if line.strip() == "token.checkpoint()"
    )

    def worker(mode: BotMode, token: CancellationToken) -> None:
        invoked.set()

    def trace(frame: FrameType, event: str, arg: object) -> object:
        if (
            frame.f_code.co_name == "run"
            and event == "line"
            and frame.f_lineno == preflight_line
        ):
            before_preflight.set()
            assert allow_preflight.wait(timeout=1)
        return trace

    settrace(trace)
    try:
        controller.start(BotMode.MAIN_VILLAGE, worker)
        assert before_preflight.wait(timeout=1)
        controller.stop()
        allow_preflight.set()
        controller.join(timeout=1)
    finally:
        settrace(None)

    assert not invoked.is_set()
    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.STOPPING,
        BotState.IDLE,
    ]


def test_stop_suppresses_error_from_worker_that_raises_after_cancellation() -> None:
    events = EventBus()
    controller = BotController(events)
    worker_started = Event()
    raise_error = Event()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        worker_started.set()
        assert raise_error.wait(timeout=1)
        raise RuntimeError("unexpected failure")

    controller.start(BotMode.MAIN_VILLAGE, worker)
    assert worker_started.wait(timeout=1)
    controller.stop()
    raise_error.set()
    controller.join(timeout=1)

    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.STOPPING,
        BotState.IDLE,
    ]


def test_stop_active_worker_publishes_stopping_then_idle() -> None:
    events = EventBus()
    controller = BotController(events)
    worker_started = Event()
    check_cancellation = Event()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        worker_started.set()
        assert check_cancellation.wait(timeout=1)
        token.checkpoint()

    controller.start(BotMode.MAIN_VILLAGE, worker)
    assert worker_started.wait(timeout=1)
    controller.stop()
    check_cancellation.set()
    controller.join(timeout=1)

    assert [event.state for event in events.drain()] == [
        BotState.RUNNING,
        BotState.STOPPING,
        BotState.IDLE,
    ]


def test_stop_paused_worker_publishes_stopping_then_idle() -> None:
    events = EventBus()
    controller = BotController(events)
    paused = Event()
    invoked = Event()
    original_publish = events.publish

    def publish(event: BotEvent) -> None:
        original_publish(event)
        if event.state is BotState.PAUSED:
            paused.set()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        invoked.set()

    with patch.object(events, "publish", side_effect=publish):
        controller.pause()
        controller.start(BotMode.MAIN_VILLAGE, worker)
        assert paused.wait(timeout=1)
        controller.stop()
        controller.join(timeout=1)

    assert not invoked.is_set()
    assert [event.state for event in events.drain()] == [
        BotState.PAUSED,
        BotState.STOPPING,
        BotState.IDLE,
    ]


def test_cancellation_token_wait_is_interruptible() -> None:
    stopped = Event()
    resumed = Event()
    resumed.set()
    token = CancellationToken(stopped, resumed)
    finished = Event()
    errors: list[Exception] = []

    def wait() -> None:
        try:
            token.wait(0.3)
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=wait)
    thread.start()
    time.sleep(0.02)
    stopped.set()

    assert finished.wait(timeout=0.2)
    thread.join(timeout=1)
    assert len(errors) == 1
    assert isinstance(errors[0], CancelledError)
