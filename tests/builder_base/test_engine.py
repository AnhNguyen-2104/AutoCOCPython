from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import pytest

from autococ.builder_base.engine import BattleOutcome, BuilderBaseEngine, SafetyStop
from autococ.builder_base.models import BuilderObservation, BuilderScene, Viewport
from autococ.config.models import BuilderBaseSettings
from autococ.events import EventBus


@dataclass
class FakeToken:
    stop_at_checkpoint: int | None = None
    checkpoints: int = 0
    cancelled: bool = False

    def checkpoint(self) -> None:
        self.checkpoints += 1
        if self.cancelled or self.stop_at_checkpoint == self.checkpoints:
            raise RuntimeError("stopped")

    def wait(self, seconds: float) -> None:
        self.checkpoint()


@dataclass
class FakePort:
    observations: deque[BuilderObservation]
    outcomes: deque[BattleOutcome]
    calls: list[str] = field(default_factory=list)
    confirmed: bool = True
    cancel_after_call: str | None = None

    def _record(self, token: FakeToken, call: str) -> None:
        self.calls.append(call)
        if call == self.cancel_after_call:
            token.cancelled = True

    def observe(self, token: FakeToken) -> BuilderObservation:
        self._record(token, "observe:home")
        return self.observations.popleft()

    def scene_is_confirmed(self, candidate: BuilderObservation) -> bool:
        return self.confirmed and candidate.confidence >= 0.90

    def open_attack(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self._record(token, "open_attack")

    def find_match(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self._record(token, "find_match")

    def deploy(self, token: FakeToken, *, stage: int) -> None:
        self._record(token, f"deploy:stage{stage}")

    def monitor_battle(self, token: FakeToken, *, stage: int) -> BattleOutcome:
        self._record(token, f"monitor:stage{stage}")
        return self.outcomes.popleft()

    def return_home(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self._record(token, "return_home")

    def wait_for_scene(
        self, token: FakeToken, expected: BuilderScene, *, timeout_s: float
    ) -> BuilderObservation:
        self._record(token, f"wait:{expected.value}")
        return self.observations.popleft()


def observation(scene: BuilderScene, confidence: float = 0.95) -> BuilderObservation:
    return BuilderObservation(scene, confidence, Viewport(1600, 900))


def engine(
    port: FakePort, settings: BuilderBaseSettings | None = None, **kwargs: object
) -> BuilderBaseEngine:
    return BuilderBaseEngine(port, settings or BuilderBaseSettings(), EventBus(), **kwargs)


def one_stage_port(*, cancel_after_call: str | None = None) -> FakePort:
    return FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        ),
        deque([BattleOutcome.RESULT]),
        cancel_after_call=cancel_after_call,
    )


def two_stage_port(*, cancel_after_call: str | None = None) -> FakePort:
    return FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        ),
        deque([BattleOutcome.SECOND_STAGE, BattleOutcome.RESULT]),
        cancel_after_call=cancel_after_call,
    )


def test_two_stage_flow_has_the_exact_confirmed_order() -> None:
    port = FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        ),
        deque([BattleOutcome.SECOND_STAGE, BattleOutcome.RESULT]),
    )

    engine(port).run(FakeToken())

    assert port.calls == [
        "observe:home",
        "open_attack",
        "wait:match_menu",
        "find_match",
        "wait:stage1_prep",
        "deploy:stage1",
        "monitor:stage1",
        "deploy:stage2",
        "monitor:stage2",
        "wait:result",
        "return_home",
        "wait:home",
    ]


def test_enabled_two_stage_mode_falls_back_safely_when_stage_two_is_not_confirmed() -> None:
    port = FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        ),
        deque([BattleOutcome.RESULT]),
    )

    engine(port, settings=BuilderBaseSettings(two_stage_enabled=True)).run(FakeToken())

    assert "deploy:stage2" not in port.calls
    assert "monitor:stage2" not in port.calls


def test_completion_requires_confirmed_returned_home_before_next_battle() -> None:
    port = FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.UNKNOWN, 0.0),
            ]
        ),
        deque([BattleOutcome.RESULT]),
    )

    with pytest.raises(SafetyStop, match="confirmed home"):
        engine(port, settings=BuilderBaseSettings(two_stage_enabled=False), max_battles=2).run(
            FakeToken()
        )

    assert port.calls.count("open_attack") == 1


@pytest.mark.parametrize(("max_battles", "expected_completed"), [(1, 1), (3, 3)])
def test_positive_run_limit_completes_exactly_n_battles(
    max_battles: int, expected_completed: int
) -> None:
    observations = [observation(BuilderScene.HOME)]
    for _ in range(expected_completed):
        observations.extend(
            [
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        )
    port = FakePort(deque(observations), deque([BattleOutcome.RESULT] * expected_completed))

    engine(
        port,
        settings=BuilderBaseSettings(two_stage_enabled=False),
        max_battles=max_battles,
    ).run(FakeToken())

    assert port.calls.count("open_attack") == expected_completed
    assert port.calls.count("return_home") == expected_completed


def test_continuous_mode_obeys_its_test_only_bound() -> None:
    observations = [observation(BuilderScene.HOME)]
    for _ in range(3):
        observations.extend(
            [
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
                observation(BuilderScene.HOME),
            ]
        )
    port = FakePort(
        deque(observations),
        deque([BattleOutcome.RESULT] * 3),
    )

    engine(
        port,
        settings=BuilderBaseSettings(two_stage_enabled=False),
        max_battles=0,
        continuous_test_limit=3,
    ).run(FakeToken())

    assert port.calls.count("return_home") == 3
    assert port.calls.count("open_attack") == 3


def test_safety_stop_publishes_diagnostic_event() -> None:
    class TimeoutPort(FakePort):
        def wait_for_scene(
            self, token: FakeToken, expected: BuilderScene, *, timeout_s: float
        ) -> BuilderObservation:
            self.calls.append(f"wait:{expected.value}")
            raise SafetyStop("Timed out waiting for match menu")

    port = TimeoutPort(deque([observation(BuilderScene.HOME)]), deque())
    events = EventBus()

    with pytest.raises(SafetyStop, match="Timed out"):
        BuilderBaseEngine(port, BuilderBaseSettings(), events).run(FakeToken())

    assert events.drain()[-1].details == {
        "phase": "safety_stop",
        "reason": "Timed out waiting for match menu",
    }


def test_checkpoint_prevents_return_home_after_cancellation() -> None:
    port = FakePort(
        deque(
            [
                observation(BuilderScene.HOME),
                observation(BuilderScene.MATCH_MENU),
                observation(BuilderScene.STAGE1_PREP),
                observation(BuilderScene.RESULT),
            ]
        ),
        deque([BattleOutcome.RESULT]),
    )

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, settings=BuilderBaseSettings(two_stage_enabled=False)).run(
            FakeToken(stop_at_checkpoint=8)
        )

    assert "return_home" not in port.calls


@pytest.mark.parametrize(
    ("stop_at", "expected_calls"),
    [
        (1, []),
        (2, ["observe:home"]),
        (3, ["observe:home", "open_attack"]),
        (4, ["observe:home", "open_attack", "wait:match_menu"]),
        (5, ["observe:home", "open_attack", "wait:match_menu", "find_match"]),
        (
            6,
            ["observe:home", "open_attack", "wait:match_menu", "find_match", "wait:stage1_prep"],
        ),
        (
            7,
            [
                "observe:home",
                "open_attack",
                "wait:match_menu",
                "find_match",
                "wait:stage1_prep",
                "deploy:stage1",
            ],
        ),
        (
            8,
            [
                "observe:home",
                "open_attack",
                "wait:match_menu",
                "find_match",
                "wait:stage1_prep",
                "deploy:stage1",
                "monitor:stage1",
            ],
        ),
        (
            9,
            [
                "observe:home",
                "open_attack",
                "wait:match_menu",
                "find_match",
                "wait:stage1_prep",
                "deploy:stage1",
                "monitor:stage1",
                "wait:result",
            ],
        ),
        (
            10,
            [
                "observe:home",
                "open_attack",
                "wait:match_menu",
                "find_match",
                "wait:stage1_prep",
                "deploy:stage1",
                "monitor:stage1",
                "wait:result",
                "return_home",
            ],
        ),
    ],
)
def test_cancellation_before_each_engine_port_call_stops_at_that_checkpoint(
    stop_at: int, expected_calls: list[str]
) -> None:
    port = one_stage_port()

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, settings=BuilderBaseSettings(two_stage_enabled=False)).run(
            FakeToken(stop_at_checkpoint=stop_at)
        )

    assert port.calls == expected_calls


@pytest.mark.parametrize(
    "cancel_after_call",
    [
        "observe:home",
        "open_attack",
        "wait:match_menu",
        "find_match",
        "wait:stage1_prep",
        "deploy:stage1",
        "monitor:stage1",
        "wait:result",
        "return_home",
        "wait:home",
    ],
)
def test_cancellation_after_each_engine_port_call_prevents_later_calls(
    cancel_after_call: str,
) -> None:
    port = one_stage_port(cancel_after_call=cancel_after_call)

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, settings=BuilderBaseSettings(two_stage_enabled=False)).run(FakeToken())

    assert port.calls[-1] == cancel_after_call


@pytest.mark.parametrize(
    ("stop_at", "cancel_after_call", "expected_last_call"),
    [
        (8, None, "monitor:stage1"),
        (9, None, "deploy:stage2"),
        (None, "deploy:stage2", "deploy:stage2"),
        (None, "monitor:stage2", "monitor:stage2"),
    ],
)
def test_two_stage_cancellation_stops_before_or_after_each_second_stage_port_call(
    stop_at: int | None, cancel_after_call: str | None, expected_last_call: str
) -> None:
    port = two_stage_port(cancel_after_call=cancel_after_call)

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port).run(FakeToken(stop_at_checkpoint=stop_at))

    assert port.calls[-1] == expected_last_call
