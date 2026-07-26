import time
from threading import Event, Lock, Thread
from unittest.mock import patch

from autococ.controller import BotController, CancellationToken
from autococ.domain import BotMode
from autococ.events import BotState, EventBus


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


def test_pause_blocks_until_resume() -> None:
    events = EventBus()
    controller = BotController(events)
    reached: list[str] = []

    def worker(mode: BotMode, token: CancellationToken) -> None:
        reached.append(mode.value)
        token.checkpoint()
        reached.append("resumed")

    controller.pause()
    controller.start(BotMode.BUILDER_BASE, worker)
    time.sleep(0.05)
    assert reached == [BotMode.BUILDER_BASE.value]

    controller.resume()
    controller.join(timeout=1)
    assert reached[-1] == "resumed"


def test_stop_when_idle_leaves_controller_idle() -> None:
    events = EventBus()
    controller = BotController(events)

    controller.stop()

    assert controller.state is BotState.IDLE
    assert events.drain() == []


def test_starting_while_paused_remains_paused_until_resume() -> None:
    events = EventBus()
    controller = BotController(events)
    reached_checkpoint = Event()

    def worker(mode: BotMode, token: CancellationToken) -> None:
        reached_checkpoint.set()
        token.checkpoint()

    controller.pause()
    controller.start(BotMode.MAIN_VILLAGE, worker)
    assert reached_checkpoint.wait(timeout=1)

    assert controller.state is BotState.PAUSED

    controller.resume()
    controller.join(timeout=1)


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
