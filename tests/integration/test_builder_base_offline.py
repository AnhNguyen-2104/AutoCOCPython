"""Offline Builder Base replays; no emulator, ADB runner, or live input is used."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pytest

from autococ.adb.session import DeviceSession
from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.deployment import (
    BUILDER_EXCLUSIONS,
    BuilderCardScanner,
    BuilderDeploymentExecutor,
    BuilderDeployZoneDetector,
    point_in_rect,
)
from autococ.builder_base.engine import BuilderBaseEngine
from autococ.builder_base.models import BuilderObservation, BuilderScene
from autococ.builder_base.port import (
    BuilderBaseDevicePort,
    SafetyStop,
    observation_confirms_deployment_stage,
)
from autococ.builder_base.vision import BuilderBaseVision
from autococ.config.models import BuilderBaseSettings
from autococ.controller import CancelledError
from autococ.events import EventBus
from autococ.vision.geometry import Point, ScreenGeometry
from autococ.vision.templates import TemplateMatcher

PROJECT_ROOT = Path(__file__).parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "builder_base"
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"
MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "deploy_zone.onnx"
RELOCATED_ABILITY_CENTER = Point(262, 789)


@dataclass(frozen=True)
class ReplayFrame:
    name: str
    payload: bytes


@dataclass(frozen=True)
class Tap:
    x: int
    y: int
    capture_index: int


@dataclass
class ReplayClock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class OfflineReplayRunner:
    """A closed fake runner: it returns fixture bytes and merely records vectors."""

    def __init__(self, frames: list[ReplayFrame]) -> None:
        self._frames = deque(frames)
        self.captures: list[str] = []
        self.taps: list[Tap] = []
        self.clock = ReplayClock()

    def screencap(self, serial: str, timeout: float = 10) -> bytes:
        assert serial == "offline-builder-base"
        del timeout
        frame = self._frames.popleft()
        self.captures.append(frame.name)
        return frame.payload

    def tap(self, serial: str, x: int, y: int) -> None:
        assert serial == "offline-builder-base"
        self.taps.append(Tap(x, y, len(self.captures)))


class ReplayToken:
    def __init__(self, clock: ReplayClock) -> None:
        self.waits: list[float] = []
        self._clock = clock

    def checkpoint(self) -> None:
        return

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return 0

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        self.checkpoint()
        yield observation_generation is None or observation_generation == 0

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)
        self._clock.advance(seconds)


class StageGateToken(ReplayToken):
    def __init__(self, session: DeviceSession, runner: OfflineReplayRunner, kind: str) -> None:
        super().__init__(runner.clock)
        self._session = session
        self._runner = runner
        self._kind = kind
        self._armed = False
        self.input_count_at_stage_checkpoint: int | None = None

    def arm_after_stage_checkpoint(self) -> None:
        self._armed = True
        self.input_count_at_stage_checkpoint = len(self._runner.taps)

    def checkpoint(self) -> None:
        if not self._armed:
            return
        self._armed = False
        if self._kind == "cancel":
            raise CancelledError
        self._session.revoke_input()


class ReplayVision:
    def __init__(
        self,
        vision: BuilderBaseVision,
        expected: list[str],
        *,
        on_stage1_confirmed: Callable[[], None] | None = None,
    ) -> None:
        self._vision = vision
        self._expected = deque(expected)
        self._on_stage1_confirmed = on_stage1_confirmed
        self.battle_ability_centers: list[Point] = []

    def observe(self, frame: np.ndarray) -> BuilderObservation:
        actual = self._vision.observe(frame)
        expected = self._expected.popleft()
        if expected == "stage1_prep":
            assert actual.scene is BuilderScene.STAGE1_PREP
            self._on_stage1_confirmed and self._on_stage1_confirmed()
            return actual
        if expected == "battle_75":
            assert actual.scene is BuilderScene.STAGE2_BATTLE
            assert actual.ability_center is not None
            self.battle_ability_centers.append(actual.ability_center)
            return BuilderObservation(
                BuilderScene.BATTLE,
                0.95,
                actual.viewport,
                end_center=actual.end_center,
                ability_center=actual.ability_center,
                damage_percent=75,
                damage_confidence=0.95,
            )
        scene = BuilderScene(expected)
        assert actual.scene is scene
        return actual


class ScriptedCards:
    def __init__(
        self,
        stage1: np.ndarray,
        stage2: np.ndarray,
        card: Point,
        *,
        stage1_units: int,
        stage2_units: int,
    ) -> None:
        self._stage1 = stage1
        self._stage2 = stage2
        self._card = card
        self._remaining = {"stage1": stage1_units, "stage2": stage2_units}

    def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
        key = "stage1" if np.array_equal(frame, self._stage1) else "stage2"
        assert np.array_equal(frame, self._stage1) or np.array_equal(frame, self._stage2)
        if self._remaining[key] == 0:
            return ()
        self._remaining[key] -= 1
        return (self._card,)


class RecordingZones:
    def __init__(self, detector: BuilderDeployZoneDetector) -> None:
        self._detector = detector
        self.points: dict[int, tuple[Point, ...]] = {}

    def points_for_stage(self, frame: np.ndarray, *, stage: Literal[1, 2]) -> tuple[Point, ...]:
        points = self._detector.points_for_stage(frame, stage=stage)
        self.points[stage] = points
        return points


def fixture(name: str) -> ReplayFrame:
    return ReplayFrame(name.removesuffix("_1600x900.png"), (FIXTURES / name).read_bytes())


def image(name: str) -> np.ndarray:
    frame = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


def current_battle_rescan_fixture() -> ReplayFrame:
    """Relocate only the active-machine template in an approved battle fixture."""
    assets = BuilderBaseAssetRegistry(TEMPLATE_ROOT)
    vision = BuilderBaseVision(assets, matcher=TemplateMatcher())
    frame = image("stage2_battle_1600x900.png").copy()
    before = vision.observe(frame)
    assert before.scene is BuilderScene.STAGE2_BATTLE
    assert before.ability_center is not None
    template = assets.template("battle_copter_active")
    half_width = template.shape[1] // 2
    half_height = template.shape[0] // 2
    source_left = before.ability_center.x - half_width
    source_top = before.ability_center.y - half_height
    target_left = RELOCATED_ABILITY_CENTER.x - half_width
    target_top = RELOCATED_ABILITY_CENTER.y - half_height
    source_bounds = (
        slice(source_top, source_top + template.shape[0]),
        slice(source_left, source_left + template.shape[1]),
    )
    target_bounds = (
        slice(target_top, target_top + template.shape[0]),
        slice(target_left, target_left + template.shape[1]),
    )
    frame[source_bounds] = 0
    frame[target_bounds] = template
    after = vision.observe(frame)
    assert after.scene is BuilderScene.STAGE2_BATTLE
    assert after.ability_center == RELOCATED_ABILITY_CENTER
    encoded, payload = cv2.imencode(".png", frame)
    assert encoded
    return ReplayFrame("stage2_battle_relocated_ability", payload.tobytes())


def compose_replay(
    frames: list[ReplayFrame],
    expected_scenes: list[str],
    *,
    two_stage_enabled: bool,
    stage1_units: int,
    stage2_units: int,
    on_stage1_confirmed: Callable[[], None] | None = None,
) -> tuple[
    BuilderBaseEngine,
    OfflineReplayRunner,
    ReplayVision,
    RecordingZones,
    EventBus,
    DeviceSession,
]:
    assets = BuilderBaseAssetRegistry(TEMPLATE_ROOT)
    matcher = TemplateMatcher()
    raw_vision = BuilderBaseVision(assets, matcher=matcher)
    stage1 = image("stage1_prep_1600x900.png")
    stage2 = image("stage2_battle_1600x900.png")
    scanner = BuilderCardScanner(assets, matcher, ScreenGeometry(1600, 900))
    first_card = scanner.deployable_cards(stage1)[0]
    runner = OfflineReplayRunner(frames)
    session = DeviceSession(runner, "offline-builder-base")
    session.frame_size()
    zones = RecordingZones(BuilderDeployZoneDetector(MODEL_PATH, ScreenGeometry(1600, 900)))
    executor = BuilderDeploymentExecutor(
        session,
        zones=zones,
        cards=ScriptedCards(
            stage1,
            stage2,
            first_card,
            stage1_units=stage1_units,
            stage2_units=stage2_units,
        ),
        stage_validator=lambda frame, stage: observation_confirms_deployment_stage(
            raw_vision.observe(frame),
            stage,
        ),
        clock=runner.clock,
    )
    vision = ReplayVision(raw_vision, expected_scenes, on_stage1_confirmed=on_stage1_confirmed)
    settings = BuilderBaseSettings(
        two_stage_enabled=two_stage_enabled,
        ability_first_delay_s=1.0,
        ability_interval_s=5.0,
        max_battles_per_run=1,
    )
    events = EventBus()
    port = BuilderBaseDevicePort(
        session,
        vision,
        executor,
        settings,
        clock=runner.clock,
    )
    return (
        BuilderBaseEngine(port, settings, events, max_battles=1),
        runner,
        vision,
        zones,
        events,
        session,
    )


def assert_safe_vectors(taps: list[Tap]) -> None:
    assert all(0 <= tap.x < 1600 and 0 <= tap.y < 900 for tap in taps)
    assert all(
        not point_in_rect(exclusion, Point(tap.x, tap.y))
        for tap in taps
        for exclusion in BUILDER_EXCLUSIONS
    )


def test_offline_two_stage_replay_has_exact_safe_input_order_and_one_completion() -> None:
    engine, runner, vision, zones, events, _ = compose_replay(
        [
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            current_battle_rescan_fixture(),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("home_1600x900.png"),
        ],
        [
            "home",
            "home",
            "match_menu",
            "match_menu",
            "stage1_prep",
            "stage1_prep",
            "battle_75",
            "battle_75",
            "battle_75",
            "stage2_battle",
            "stage2_battle",
            "stage2_battle",
            "result",
            "result",
            "result",
            "home",
        ],
        two_stage_enabled=True,
        stage1_units=2,
        stage2_units=1,
    )
    token = ReplayToken(runner.clock)

    engine.run(token)

    assert [(tap.x, tap.y) for tap in runner.taps] == [
        (104, 833),
        (1187, 591),
        (183, 861),
        (1419, 699),
        (183, 861),
        (1419, 100),
        (262, 789),
        (183, 861),
        (653, 626),
        (797, 759),
    ]
    assert runner.taps[3].capture_index < runner.taps[5].capture_index
    assert vision.battle_ability_centers == [
        Point(162, 789),
        Point(162, 789),
        RELOCATED_ABILITY_CENTER,
    ]
    assert Point(runner.taps[6].x, runner.taps[6].y) == vision.battle_ability_centers[2]
    assert Point(runner.taps[6].x, runner.taps[6].y) != vision.battle_ability_centers[0]
    assert runner.taps[8].x == zones.points[2][0].x
    assert runner.taps[8].y == zones.points[2][0].y
    assert runner.captures == [
        "home",
        "home",
        "home",
        "attack_menu",
        "attack_menu",
        "stage1_prep",
        "stage1_prep",
        "stage1_prep",
        "stage1_prep",
        "stage1_prep",
        "stage1_prep",
        "stage1_prep",
        "stage2_battle",
        "stage2_battle",
        "stage2_battle_relocated_ability",
        "stage2_battle",
        "stage2_battle",
        "stage2_battle",
        "stage2_battle",
        "stage2_battle",
        "stage2_battle",
        "result",
        "result",
        "result",
        "home",
    ]
    assert token.waits == [1.0, 2.0]
    assert_safe_vectors(runner.taps)
    assert [event.details["phase"] for event in events.drain()].count("returned_home") == 1


def test_offline_one_stage_replay_never_deploys_stage_two() -> None:
    engine, runner, _, zones, events, _ = compose_replay(
        [
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage2_battle_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("result_1600x900.png"),
            fixture("home_1600x900.png"),
        ],
        [
            "home",
            "home",
            "match_menu",
            "match_menu",
            "stage1_prep",
            "stage1_prep",
            "battle_75",
            "result",
            "result",
            "result",
            "home",
        ],
        two_stage_enabled=True,
        stage1_units=1,
        stage2_units=0,
    )

    engine.run(ReplayToken(runner.clock))

    assert [(tap.x, tap.y) for tap in runner.taps] == [
        (104, 833),
        (1187, 591),
        (183, 861),
        (1419, 699),
        (797, 759),
    ]
    assert 2 not in zones.points
    assert_safe_vectors(runner.taps)
    assert [event.details["phase"] for event in events.drain()].count("returned_home") == 1


@pytest.mark.parametrize(
    ("kind", "expected_error"),
    [("cancel", CancelledError), ("revoke", SafetyStop)],
)
def test_stage_checkpoint_cancellation_or_revocation_emits_no_later_input_vector(
    kind: str, expected_error: type[RuntimeError]
) -> None:
    holder: dict[str, StageGateToken] = {}
    engine, runner, _, _, _, session = compose_replay(
        [
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("home_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("attack_menu_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
            fixture("stage1_prep_1600x900.png"),
        ],
        [
            "home",
            "home",
            "match_menu",
            "match_menu",
            "stage1_prep",
            "stage1_prep",
        ],
        two_stage_enabled=True,
        stage1_units=1,
        stage2_units=0,
        on_stage1_confirmed=lambda: holder["token"].arm_after_stage_checkpoint(),
    )
    token = StageGateToken(session, runner, kind)
    holder["token"] = token

    with pytest.raises(expected_error):
        engine.run(token)

    assert token.input_count_at_stage_checkpoint == 2
    assert len(runner.taps) == token.input_count_at_stage_checkpoint
