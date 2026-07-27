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

    def checkpoint(self) -> None:
        self.checkpoints += 1
        if self.stop_at_checkpoint == self.checkpoints:
            raise RuntimeError("stopped")

    def wait(self, seconds: float) -> None:
        self.checkpoint()


@dataclass
class FakePort:
    observations: deque[BuilderObservation]
    outcomes: deque[BattleOutcome]
    calls: list[str] = field(default_factory=list)
    confirmed: bool = True

    def observe(self, token: FakeToken) -> BuilderObservation:
        self.calls.append("observe:home")
        return self.observations.popleft()

    def scene_is_confirmed(self, candidate: BuilderObservation) -> bool:
        return self.confirmed and candidate.confidence >= 0.90

    def open_attack(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self.calls.append("open_attack")

    def find_match(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self.calls.append("find_match")

    def deploy(self, token: FakeToken, *, stage: int) -> None:
        self.calls.append(f"deploy:stage{stage}")

    def monitor_battle(self, token: FakeToken, *, stage: int) -> BattleOutcome:
        self.calls.append(f"monitor:stage{stage}")
        return self.outcomes.popleft()

    def return_home(self, candidate: BuilderObservation, token: FakeToken) -> None:
        self.calls.append("return_home")

    def wait_for_scene(
        self, token: FakeToken, expected: BuilderScene, *, timeout_s: float
    ) -> BuilderObservation:
        self.calls.append(f"wait:{expected.value}")
        return self.observations.popleft()


def observation(scene: BuilderScene, confidence: float = 0.95) -> BuilderObservation:
    return BuilderObservation(scene, confidence, Viewport(1600, 900))


def engine(
    port: FakePort, settings: BuilderBaseSettings | None = None, **kwargs: object
) -> BuilderBaseEngine:
    return BuilderBaseEngine(port, settings or BuilderBaseSettings(), EventBus(), **kwargs)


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


def test_one_stage_fallback_omits_stage_two_work() -> None:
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

    engine(port, settings=BuilderBaseSettings(two_stage_enabled=False)).run(FakeToken())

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


def test_positive_run_limit_completes_exactly_n_battles() -> None:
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
    port = FakePort(deque(observations), deque([BattleOutcome.RESULT] * 3))

    engine(port, settings=BuilderBaseSettings(two_stage_enabled=False), max_battles=3).run(
        FakeToken()
    )

    assert port.calls.count("open_attack") == 3
    assert port.calls.count("return_home") == 3


def test_continuous_mode_obeys_its_test_only_bound() -> None:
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

    engine(
        port,
        settings=BuilderBaseSettings(two_stage_enabled=False),
        max_battles=0,
        continuous_test_limit=1,
    ).run(FakeToken())

    assert port.calls.count("open_attack") == 1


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
