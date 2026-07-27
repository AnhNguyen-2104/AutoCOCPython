from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autococ.builder_base.engine import BattleOutcome
from autococ.builder_base.models import BuilderObservation, BuilderScene, Viewport
from autococ.builder_base.port import BuilderBaseDevicePort, SafetyStop
from autococ.controller import CancelledError
from autococ.vision.geometry import Point


@dataclass
class FakeToken:
    cancelled: bool = False
    cancel_after_wait: bool = False
    waits: list[float] = field(default_factory=list)

    def checkpoint(self) -> None:
        if self.cancelled:
            raise RuntimeError("cancelled")

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)
        self.cancelled = self.cancel_after_wait


@dataclass
class SchedulerToken:
    cancel_after_waits: int
    waits: list[float] = field(default_factory=list)
    cancelled: bool = False

    def checkpoint(self) -> None:
        if self.cancelled:
            raise RuntimeError("cancelled")

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)
        self.cancelled = len(self.waits) >= self.cancel_after_waits


@dataclass
class CancelOnCheckpointToken:
    stop_at_checkpoint: int
    checkpoints: int = 0

    def checkpoint(self) -> None:
        self.checkpoints += 1
        if self.checkpoints == self.stop_at_checkpoint:
            raise CancelledError

    def wait(self, seconds: float) -> None:
        self.checkpoint()


@dataclass
class FakeSession:
    frames: deque[bytes] = field(default_factory=deque)
    actions: list[tuple[str, int, int]] = field(default_factory=list)
    revoked: bool = False
    captures: int = 0

    def capture_png(self) -> bytes:
        self.captures += 1
        return self.frames.popleft()

    def tap(self, token: FakeToken, x: int, y: int) -> None:
        token.checkpoint()
        if self.revoked:
            raise RuntimeError("input authority has been revoked")
        self.actions.append(("tap", x, y))


class FakeVision:
    def __init__(self, observations: dict[int, BuilderObservation]) -> None:
        self._observations = observations

    def observe(self, frame: np.ndarray) -> BuilderObservation:
        return self._observations[int(frame[0, 0, 0])]


@dataclass
class FakeExecutor:
    calls: list[tuple[int, bool]] = field(default_factory=list)

    def deploy_remaining(
        self, frame: np.ndarray, *, stage: int, token: FakeToken, allow_empty: bool
    ) -> int:
        token.checkpoint()
        self.calls.append((stage, allow_empty))
        return 1


def png(seed: int) -> bytes:
    encoded, payload = cv2.imencode(".png", np.full((90, 160, 3), seed, dtype=np.uint8))
    assert encoded
    return payload.tobytes()


def observation(
    scene: BuilderScene,
    *,
    confidence: float = 0.95,
    attack: Point | None = None,
    find: Point | None = None,
    ability: Point | None = None,
    returned: Point | None = None,
    damage: int | None = None,
    damage_confidence: float = 0.0,
) -> BuilderObservation:
    return BuilderObservation(
        scene=scene,
        confidence=confidence,
        viewport=Viewport(160, 90),
        attack_center=attack,
        find_center=find,
        ability_center=ability,
        return_center=returned,
        damage_percent=damage,
        damage_confidence=damage_confidence,
    )


def port_for(
    observations: dict[int, BuilderObservation],
    *,
    frames: list[int] | None = None,
    two_stage_enabled: bool = True,
    ability_first_delay_s: float = 1.0,
    ability_interval_s: float = 5.0,
    ability_max_uses: int = 2,
) -> tuple[BuilderBaseDevicePort, FakeSession, FakeExecutor]:
    session = FakeSession(deque(png(seed) for seed in frames or []))
    executor = FakeExecutor()
    settings = SimpleNamespace(
        ability_first_delay_s=ability_first_delay_s,
        ability_interval_s=ability_interval_s,
        ability_max_uses=ability_max_uses,
        two_stage_enabled=two_stage_enabled,
    )
    port = BuilderBaseDevicePort(session, FakeVision(observations), executor, settings)
    return port, session, executor


def test_port_uses_only_confirmed_centers() -> None:
    home = observation(BuilderScene.HOME, attack=Point(31, 41))
    menu = observation(BuilderScene.MATCH_MENU, find=Point(32, 42))
    battle = observation(BuilderScene.BATTLE, ability=Point(33, 43))
    result = observation(BuilderScene.RESULT, returned=Point(34, 44))
    port, session, _ = port_for({})
    token = FakeToken()

    port.open_attack(home, token)
    port.find_match(menu, token)
    assert port.use_ability(battle, token)
    port.return_home(result, token)

    assert session.actions == [
        ("tap", 31, 41),
        ("tap", 32, 42),
        ("tap", 33, 43),
        ("tap", 34, 44),
    ]


@pytest.mark.parametrize(
    ("method", "candidate"),
    [
        ("open_attack", observation(BuilderScene.MATCH_MENU, attack=Point(1, 1))),
        ("find_match", observation(BuilderScene.HOME, find=Point(1, 1))),
        ("use_ability", observation(BuilderScene.HOME, ability=Point(1, 1))),
        ("return_home", observation(BuilderScene.BATTLE, returned=Point(1, 1))),
        ("open_attack", observation(BuilderScene.HOME, confidence=0.89, attack=Point(1, 1))),
        ("open_attack", observation(BuilderScene.HOME, attack=None)),
        ("use_ability", observation(BuilderScene.BATTLE, ability=None)),
        ("open_attack", observation(BuilderScene.HOME, attack=Point(160, 1))),
    ],
)
def test_port_rejects_unconfirmed_or_unsafe_actions(
    method: str, candidate: BuilderObservation
) -> None:
    port, session, _ = port_for({})

    with pytest.raises(SafetyStop):
        getattr(port, method)(candidate, FakeToken())

    assert session.actions == []


def test_port_checks_cancellation_and_revoked_session_before_input() -> None:
    home = observation(BuilderScene.HOME, attack=Point(31, 41))
    port, session, _ = port_for({})

    with pytest.raises(RuntimeError, match="cancelled"):
        port.open_attack(home, FakeToken(cancelled=True))
    session.revoked = True
    with pytest.raises(RuntimeError, match="revoked"):
        port.open_attack(home, FakeToken())

    assert session.actions == []


@pytest.mark.parametrize("stage", [1, 2])
def test_deployment_propagates_cancellation_from_the_executor(stage: int) -> None:
    scene = BuilderScene.STAGE1_PREP if stage == 1 else BuilderScene.STAGE2_BATTLE
    port, session, executor = port_for(
        {
            1: observation(
                scene,
                damage=100 if stage == 2 else None,
                damage_confidence=0.95 if stage == 2 else 0.0,
            )
        },
        frames=[1],
    )

    with pytest.raises(CancelledError):
        port.deploy(CancelOnCheckpointToken(stop_at_checkpoint=2), stage=stage)

    assert executor.calls == []
    assert session.actions == []


def test_polling_uses_fresh_frames_and_stops_after_bounded_waits() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.MATCH_MENU),
            2: observation(BuilderScene.HOME, attack=Point(1, 1)),
        },
        frames=[1, 2],
    )
    token = FakeToken()

    matched = port.wait_for_scene(token, BuilderScene.HOME, timeout_s=2.5)

    assert matched.scene is BuilderScene.HOME
    assert token.waits == [2.0]
    assert list(session.frames) == []


def test_battle_monitor_only_enters_second_stage_on_confirmed_full_damage() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.BATTLE, damage=100, damage_confidence=0.89),
            2: observation(
                BuilderScene.STAGE2_BATTLE,
                damage=100,
                damage_confidence=0.95,
            ),
        },
        frames=[1, 2],
    )

    outcome = port.monitor_battle(FakeToken(), stage=1)

    assert outcome is BattleOutcome.SECOND_STAGE
    assert session.actions == []


def test_deployment_uses_a_fresh_confirmed_frame_and_stage_two_allows_empty() -> None:
    port, _, executor = port_for(
        {
            1: observation(BuilderScene.STAGE1_PREP),
            2: observation(
                BuilderScene.STAGE2_BATTLE,
                damage=100,
                damage_confidence=0.95,
            ),
        },
        frames=[1, 2],
    )
    token = FakeToken()

    port.deploy(token, stage=1)
    port.deploy(token, stage=2)

    assert executor.calls == [(1, False), (2, True)]


def test_stage_two_deployment_requires_confirmed_full_damage() -> None:
    port, session, executor = port_for(
        {1: observation(BuilderScene.STAGE2_BATTLE, damage=100, damage_confidence=0.89)},
        frames=[1],
    )

    with pytest.raises(SafetyStop, match="confirmed full damage"):
        port.deploy(FakeToken(), stage=2)

    assert executor.calls == []
    assert session.actions == []


def test_missing_ability_center_is_recorded_without_input() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.BATTLE, ability=None),
            2: observation(BuilderScene.BATTLE, ability=None),
            3: observation(BuilderScene.RESULT, returned=Point(1, 1)),
        },
        frames=[1, 2, 3],
    )

    outcome = port.monitor_battle(FakeToken(), stage=1)

    assert outcome is BattleOutcome.RESULT
    assert port.skipped_ability_attempts == 1
    assert session.actions == []


def test_ability_is_not_tapped_from_a_frame_that_became_result_during_wait() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.BATTLE, ability=Point(31, 41)),
            2: observation(BuilderScene.RESULT, returned=Point(1, 1)),
        },
        frames=[1, 2],
    )

    assert port.monitor_battle(FakeToken(), stage=1) is BattleOutcome.RESULT

    assert session.actions == []


def test_ability_is_not_tapped_when_the_current_frame_changed_battle_stage() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.BATTLE, ability=Point(31, 41)),
            2: observation(
                BuilderScene.STAGE2_BATTLE,
                ability=Point(32, 42),
                damage=100,
                damage_confidence=0.95,
            ),
            3: observation(BuilderScene.RESULT, returned=Point(1, 1)),
        },
        frames=[1, 2, 3],
        two_stage_enabled=False,
    )

    assert port.monitor_battle(FakeToken(), stage=1) is BattleOutcome.RESULT

    assert session.actions == []


def test_cancellation_during_ability_wait_prevents_the_next_capture_and_input() -> None:
    port, session, _ = port_for(
        {
            1: observation(BuilderScene.BATTLE, ability=Point(31, 41)),
            2: observation(BuilderScene.RESULT, returned=Point(1, 1)),
        },
        frames=[1, 2],
    )

    with pytest.raises(RuntimeError, match="cancelled"):
        port.monitor_battle(FakeToken(cancel_after_wait=True), stage=1)

    assert session.actions == []
    assert len(session.frames) == 1


@pytest.mark.parametrize("minimum", [0.899, float("inf"), float("nan"), True])
def test_port_rejects_scene_thresholds_below_the_safety_floor_or_invalid(minimum: object) -> None:
    with pytest.raises(ValueError):
        BuilderBaseDevicePort(
            FakeSession(),
            FakeVision({}),
            FakeExecutor(),
            SimpleNamespace(two_stage_enabled=True),
            min_scene_confidence=minimum,  # type: ignore[arg-type]
        )


def test_port_accepts_exact_scene_threshold_safety_floor() -> None:
    port = BuilderBaseDevicePort(
        FakeSession(),
        FakeVision({}),
        FakeExecutor(),
        SimpleNamespace(two_stage_enabled=True),
        min_scene_confidence=0.90,
    )

    assert not port.scene_is_confirmed(observation(BuilderScene.HOME, confidence=0.899))


def test_invalid_runtime_stage_fails_before_capture_or_input() -> None:
    port, session, executor = port_for(
        {
            1: observation(
                BuilderScene.STAGE2_BATTLE,
                damage=100,
                damage_confidence=0.95,
            )
        },
        frames=[1],
    )

    with pytest.raises(SafetyStop, match="stage must be 1 or 2"):
        port.deploy(FakeToken(), stage=3)  # type: ignore[arg-type]

    assert executor.calls == []
    assert len(session.frames) == 1


def test_invalid_runtime_monitor_stage_fails_before_capture_wait_or_input() -> None:
    port, session, _ = port_for(
        {1: observation(BuilderScene.STAGE2_BATTLE, ability=Point(31, 41))},
        frames=[1],
    )
    token = FakeToken()

    with pytest.raises(SafetyStop, match="stage must be 1 or 2"):
        port.monitor_battle(token, stage=3)  # type: ignore[arg-type]

    assert session.captures == 0
    assert token.waits == []
    assert session.actions == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_port_rejects_nonfinite_present_ability_delay(value: float) -> None:
    settings = SimpleNamespace(
        two_stage_enabled=True,
        ability_first_delay_s=value,
        ability_interval_s=15.0,
        ability_max_uses=8,
    )

    with pytest.raises(ValueError, match="ability_first_delay_s"):
        BuilderBaseDevicePort(FakeSession(), FakeVision({}), FakeExecutor(), settings)


def test_scheduler_uses_default_timing_and_maximum_with_fresh_captures() -> None:
    port, session, _ = port_for(
        {1: observation(BuilderScene.BATTLE, ability=None)},
        frames=[1] * 70,
        ability_first_delay_s=10.0,
        ability_interval_s=15.0,
        ability_max_uses=8,
    )
    token = SchedulerToken(cancel_after_waits=62)

    with pytest.raises(RuntimeError, match="cancelled"):
        port.monitor_battle(token, stage=1)

    assert token.waits[:5] == [2.0] * 5
    assert token.waits[5:61] == ([2.0] * 7 + [1.0]) * 7
    assert token.waits[61:] == [2.0]
    assert port.skipped_ability_attempts == 8
    assert session.captures == 70
    assert session.actions == []


def test_one_stage_monitor_waits_for_result_instead_of_second_stage() -> None:
    port, _, _ = port_for(
        {
            1: observation(
                BuilderScene.STAGE2_BATTLE,
                damage=100,
                damage_confidence=0.95,
            ),
            2: observation(BuilderScene.RESULT, returned=Point(1, 1)),
        },
        frames=[1, 2],
        two_stage_enabled=False,
    )

    assert port.monitor_battle(FakeToken(), stage=1) is BattleOutcome.RESULT
