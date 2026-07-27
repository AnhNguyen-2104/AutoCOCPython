from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from autococ.adb.session import DeviceSession
from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.deployment import (
    BATTLEFIELD,
    BUILDER_EXCLUSIONS,
    BuilderCardScanner,
    BuilderDeploymentExecutor,
    BuilderDeploymentSafetyError,
    BuilderDeployZoneDetector,
    decode_verified_png,
    point_in_rect,
)
from autococ.vision.geometry import Point, ScreenGeometry
from autococ.vision.templates import TemplateMatcher

PROJECT_ROOT = Path(__file__).parents[2]
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"
MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "deploy_zone.onnx"
FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "builder_base"


@dataclass
class FakeClock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value


def read_fixture(name: str) -> np.ndarray:
    frame = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


def png(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", frame)
    assert ok
    return encoded.tobytes()


def live_red_hull(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(
        hsv,
        np.array((0, 90, 50), dtype=np.uint8),
        np.array((10, 255, 255), dtype=np.uint8),
    ) | cv2.inRange(
        hsv,
        np.array((170, 90, 50), dtype=np.uint8),
        np.array((180, 255, 255), dtype=np.uint8),
    )
    red[: BATTLEFIELD.top] = 0
    red[BATTLEFIELD.bottom :] = 0
    red[:, : BATTLEFIELD.left] = 0
    red[:, BATTLEFIELD.right :] = 0
    ys, xs = np.where(red > 0)
    return cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))


class FakeToken:
    def __init__(self, *, cancel_on: int | None = None) -> None:
        self.cancel_on = cancel_on
        self.checkpoints = 0
        self.generation = 0

    def checkpoint(self) -> None:
        self.checkpoints += 1
        if self.cancel_on == self.checkpoints:
            raise RuntimeError("cancelled")

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return self.generation

    @contextmanager
    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> Iterator[bool]:
        self.checkpoint()
        yield (
            observation_generation is None
            or observation_generation == self.generation
        )


class PauseOnceGenerationToken(FakeToken):
    def __init__(self, *, pause_on_generation_check: int = 2) -> None:
        super().__init__()
        self.generation_checks = 0
        self.pause_on_generation_check = pause_on_generation_check

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        self.generation_checks += 1
        if self.generation_checks == self.pause_on_generation_check:
            self.generation += 1
        return self.generation


class FakeSession:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = deque(frames)
        self.actions: list[tuple[str, int, int]] = []
        self.capture_count = 0

    def tap_observed(
        self,
        token: FakeToken,
        x: int,
        y: int,
        *,
        observation_generation: int,
    ) -> bool:
        if token.checkpoint_generation() != observation_generation:
            return False
        self.actions.append(("tap", x, y))
        return True

    def capture_png(self) -> bytes:
        self.capture_count += 1
        return png(self._frames.popleft())


class StubZones:
    def __init__(self, points: tuple[Point, ...]) -> None:
        self.points = points

    def points_for_stage(self, frame: np.ndarray, *, stage: int) -> tuple[Point, ...]:
        return self.points


class StubCards:
    def __init__(self, cards: tuple[Point, ...]) -> None:
        self.cards = cards

    def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
        return self.cards


class OneShotCards:
    def __init__(self, card: Point) -> None:
        self._card = card
        self.calls = 0

    def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
        del frame
        self.calls += 1
        return (self._card,) if self.calls == 1 else ()


class FakeModelInput:
    name = "images"


class FakeModelSession:
    def __init__(self, outputs: list[np.ndarray]) -> None:
        self.outputs = outputs

    def get_inputs(self) -> list[FakeModelInput]:
        return [FakeModelInput()]

    def run(self, names: object, values: object) -> list[np.ndarray]:
        return self.outputs


class BrokenModelSession:
    def get_inputs(self) -> list[FakeModelInput]:
        return [FakeModelInput()]

    def run(self, names: object, values: object) -> list[np.ndarray]:
        raise RuntimeError("model execution failed")


class RevokingRunner:
    def __init__(self, frame: np.ndarray) -> None:
        self.png = png(frame)
        self.input_calls: list[tuple[int, int]] = []
        self.session: DeviceSession | None = None

    def screencap(self, serial: str) -> bytes:
        if self.input_calls:
            assert self.session is not None
            self.session.revoke_input()
        return self.png

    def tap(self, serial: str, x: int, y: int) -> None:
        self.input_calls.append((x, y))


def model_outputs(*, confidence: float, box: tuple[float, float, float, float]) -> list[np.ndarray]:
    prediction = np.zeros((1, 37, 33600), dtype=np.float32)
    prediction[0, :4, 0] = box
    prediction[0, 4, 0] = confidence
    prototypes = np.zeros((1, 32, 320, 320), dtype=np.float32)
    return [prediction, prototypes]


@pytest.fixture
def assets() -> BuilderBaseAssetRegistry:
    return BuilderBaseAssetRegistry(TEMPLATE_ROOT)


@pytest.fixture
def detector() -> BuilderDeployZoneDetector:
    return BuilderDeployZoneDetector(MODEL_PATH, ScreenGeometry(1600, 900))


def test_stage_one_points_are_outside_live_red_boundary_and_ui_exclusions(
    detector: BuilderDeployZoneDetector,
) -> None:
    frame = read_fixture("stage1_prep_1600x900.png")
    points = detector.points_for_stage(frame, stage=1)
    red_hull = live_red_hull(frame)

    assert len(points) >= 2
    assert all(point_in_rect(BATTLEFIELD, point) for point in points)
    assert all(cv2.pointPolygonTest(red_hull, (point.x, point.y), False) < 0 for point in points)
    assert all(
        not point_in_rect(exclusion, point) for exclusion in BUILDER_EXCLUSIONS for point in points
    )


def test_stage_two_onnx_point_is_in_verified_live_mask(
    detector: BuilderDeployZoneDetector,
) -> None:
    points = detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)

    assert points
    assert all(point_in_rect(BATTLEFIELD, point) for point in points)


def test_card_scanner_uses_only_bottom_strip_and_deduplicates(
    assets: BuilderBaseAssetRegistry,
) -> None:
    scanner = BuilderCardScanner(assets, TemplateMatcher(), ScreenGeometry(1600, 900))
    frame = read_fixture("stage1_prep_1600x900.png")

    cards = scanner.deployable_cards(frame)

    assert cards
    assert all(80 <= card.x < 1300 and 720 <= card.y < 900 for card in cards)
    assert len({(card.x, card.y) for card in cards}) == len(cards)


def test_each_unit_recaptures_until_card_arrow_disappears() -> None:
    first_frame = read_fixture("stage1_prep_1600x900.png")
    empty_frame = np.zeros_like(first_frame)
    session = FakeSession([first_frame, first_frame, empty_frame])
    expected_card_center = Point(306, 821)
    expected_zone_point = Point(700, 300)

    class FreshCards:
        def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
            return (expected_card_center,) if np.array_equal(frame, first_frame) else ()

    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((expected_zone_point,)),
        cards=FreshCards(),
        stage_validator=lambda frame, stage: True,
    )

    deployed = executor.deploy_remaining(first_frame, stage=1, token=FakeToken(), allow_empty=False)

    assert deployed == 1
    assert session.actions == [
        ("tap", expected_card_center.x, expected_card_center.y),
        ("tap", expected_zone_point.x, expected_zone_point.y),
    ]
    assert session.capture_count == deployed * 2 + 1


def test_cancellation_between_card_and_map_taps_prevents_map_input() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    session = FakeSession([frame])
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=StubCards((Point(300, 800),)),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(RuntimeError, match="cancelled"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(cancel_on=3), allow_empty=False)

    assert session.actions == [("tap", 300, 800)]


def test_post_checkpoint_recapture_recomputes_the_safe_map_point() -> None:
    initial = np.full((900, 1600, 3), 1, dtype=np.uint8)
    after_card = np.full((900, 1600, 3), 2, dtype=np.uint8)
    no_cards = np.full((900, 1600, 3), 3, dtype=np.uint8)
    old_point = Point(700, 300)
    fresh_point = Point(900, 300)
    session = FakeSession([initial, after_card, no_cards])

    class FrameZones:
        def points_for_stage(self, frame: np.ndarray, *, stage: int) -> tuple[Point, ...]:
            del stage
            return (fresh_point,) if int(frame[0, 0, 0]) == 2 else (old_point,)

    executor = BuilderDeploymentExecutor(
        session,
        zones=FrameZones(),
        cards=OneShotCards(Point(300, 800)),
        stage_validator=lambda frame, stage: True,
    )

    assert (
        executor.deploy_remaining(initial, stage=1, token=FakeToken(), allow_empty=False)
        == 1
    )
    assert session.actions == [
        ("tap", 300, 800),
        ("tap", fresh_point.x, fresh_point.y),
    ]


def test_deployment_recaptures_card_after_pause_generation_changes() -> None:
    before_pause = np.full((900, 1600, 3), 1, dtype=np.uint8)
    after_pause = np.full((900, 1600, 3), 2, dtype=np.uint8)
    after_card = np.full((900, 1600, 3), 3, dtype=np.uint8)
    no_cards = np.full((900, 1600, 3), 4, dtype=np.uint8)
    session = FakeSession([before_pause, after_pause, after_card, no_cards])

    class FrameCards:
        def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
            marker = int(frame[0, 0, 0])
            if marker == 1:
                return (Point(300, 800),)
            if marker == 2:
                return (Point(400, 800),)
            return ()

    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=FrameCards(),
        stage_validator=lambda frame, stage: True,
    )

    assert (
        executor.deploy_remaining(
            before_pause,
            stage=1,
            token=PauseOnceGenerationToken(),
            allow_empty=False,
        )
        == 1
    )
    assert session.actions == [
        ("tap", 400, 800),
        ("tap", 700, 300),
    ]


def test_deployment_recomputes_map_point_after_pause_generation_changes() -> None:
    card_frame = np.full((900, 1600, 3), 1, dtype=np.uint8)
    before_pause = np.full((900, 1600, 3), 2, dtype=np.uint8)
    after_pause = np.full((900, 1600, 3), 3, dtype=np.uint8)
    no_cards = np.full((900, 1600, 3), 4, dtype=np.uint8)
    session = FakeSession([card_frame, before_pause, after_pause, no_cards])
    old_point = Point(700, 300)
    fresh_point = Point(900, 300)

    class FrameZones:
        def points_for_stage(self, frame: np.ndarray, *, stage: int) -> tuple[Point, ...]:
            del stage
            return (fresh_point,) if int(frame[0, 0, 0]) == 3 else (old_point,)

    class FrameCards:
        def deployable_cards(self, frame: np.ndarray) -> tuple[Point, ...]:
            return (Point(300, 800),) if int(frame[0, 0, 0]) == 1 else ()

    executor = BuilderDeploymentExecutor(
        session,
        zones=FrameZones(),
        cards=FrameCards(),
        stage_validator=lambda frame, stage: True,
    )

    assert (
        executor.deploy_remaining(
            card_frame,
            stage=1,
            token=PauseOnceGenerationToken(pause_on_generation_check=4),
            allow_empty=False,
        )
        == 1
    )
    assert session.actions == [
        ("tap", 300, 800),
        ("tap", fresh_point.x, fresh_point.y),
    ]


def test_post_checkpoint_recapture_fails_closed_when_stage_is_no_longer_proven() -> None:
    initial = np.full((900, 1600, 3), 1, dtype=np.uint8)
    changed_scene = np.full((900, 1600, 3), 2, dtype=np.uint8)
    session = FakeSession([initial, changed_scene])
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=OneShotCards(Point(300, 800)),
        stage_validator=lambda frame, stage: int(frame[0, 0, 0]) == 1,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="stage is no longer confirmed"):
        executor.deploy_remaining(initial, stage=1, token=FakeToken(), allow_empty=False)

    assert session.actions == [("tap", 300, 800)]


def test_stage_one_empty_cards_fail_but_stage_two_allows_empty() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    session = FakeSession([frame, frame])
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=StubCards(()),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="No deployable"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(), allow_empty=False)
    assert executor.deploy_remaining(frame, stage=2, token=FakeToken(), allow_empty=True) == 0


def test_decode_verified_png_rejects_malformed_capture() -> None:
    with pytest.raises(BuilderDeploymentSafetyError, match="Unable to decode"):
        decode_verified_png(b"not a PNG")


def test_executor_rejects_non_reference_frame_before_any_builder_input() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    session = FakeSession([frame])
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=OneShotCards(Point(300, 700)),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="1600x900"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(), allow_empty=False)

    assert session.actions == []


def test_executor_rejects_stage_two_input_when_work_consumes_the_deadline() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    clock = FakeClock()
    session = FakeSession([frame])

    class DeadlineConsumingCards:
        def deployable_cards(self, current: np.ndarray) -> tuple[Point, ...]:
            del current
            clock.value = 1.0
            return (Point(300, 800),)

    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=DeadlineConsumingCards(),
        stage_validator=lambda current, stage: True,
        clock=clock,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="deadline"):
        executor.deploy_remaining(
            frame,
            stage=2,
            token=FakeToken(),
            allow_empty=False,
            deadline=1.0,
        )

    assert session.actions == []


def test_stage_two_rejects_malformed_onnx_tensor_before_any_input() -> None:
    detector = BuilderDeployZoneDetector(
        MODEL_PATH,
        ScreenGeometry(1600, 900),
        session_factory=lambda path: FakeModelSession([np.zeros((1,), dtype=np.float32)]),
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="model outputs"):
        detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)


def test_stage_two_rejects_confidence_below_threshold() -> None:
    detector = BuilderDeployZoneDetector(
        MODEL_PATH,
        ScreenGeometry(1600, 900),
        session_factory=lambda path: FakeModelSession(
            model_outputs(confidence=0.399, box=(640, 640, 900, 900))
        ),
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="No verified"):
        detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)


def test_stage_two_wraps_model_execution_errors_as_safety_errors() -> None:
    detector = BuilderDeployZoneDetector(
        MODEL_PATH,
        ScreenGeometry(1600, 900),
        session_factory=lambda path: BrokenModelSession(),
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="model execution"):
        detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)


def test_stage_two_rejects_a_verified_mask_that_only_overlaps_ui() -> None:
    detector = BuilderDeployZoneDetector(
        MODEL_PATH,
        ScreenGeometry(1600, 900),
        session_factory=lambda path: FakeModelSession(
            model_outputs(confidence=0.40, box=(120, 960, 300, 200))
        ),
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="mask is too small"):
        detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)


def test_executor_rejects_unsafe_transformed_point_before_card_tap() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    session = FakeSession([frame])
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(200, 600),)),
        cards=StubCards((Point(300, 800),)),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="excluded UI"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(), allow_empty=False)

    assert session.actions == []


def test_stage_one_rejects_scattered_red_noise_as_a_boundary(
    detector: BuilderDeployZoneDetector,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    random = np.random.default_rng(7)
    xs = random.integers(BATTLEFIELD.left, BATTLEFIELD.right, size=500)
    ys = random.integers(BATTLEFIELD.top, BATTLEFIELD.bottom, size=500)
    frame[ys, xs] = (0, 0, 255)

    with pytest.raises(BuilderDeploymentSafetyError, match="red deployment boundary"):
        detector.points_for_stage(frame, stage=1)


def test_stage_one_uses_only_the_exterior_of_a_closed_red_boundary(
    detector: BuilderDeployZoneDetector,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    cv2.rectangle(frame, (220, 120), (1380, 680), (0, 0, 255), thickness=6)

    points = detector.points_for_stage(frame, stage=1)

    assert len(points) >= 2
    assert all(not (220 < point.x < 1380 and 120 < point.y < 680) for point in points)


def test_stage_two_rejects_object_tensors_with_valid_shapes() -> None:
    prediction = np.zeros((1, 37, 33600), dtype=object)
    prototypes = np.zeros((1, 32, 320, 320), dtype=object)
    detector = BuilderDeployZoneDetector(
        MODEL_PATH,
        ScreenGeometry(1600, 900),
        session_factory=lambda path: FakeModelSession([prediction, prototypes]),
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="model output"):
        detector.points_for_stage(read_fixture("stage2_battle_1600x900.png"), stage=2)


def test_executor_stops_after_device_session_revocation_without_next_input() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    runner = RevokingRunner(frame)
    session = DeviceSession(runner, "fake-builder-base")
    session.frame_size()
    runner.session = session
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=StubCards((Point(300, 800),)),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(RuntimeError, match="revoked"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(), allow_empty=False)

    assert runner.input_calls == [(300, 800)]


def test_executor_stops_at_the_twelve_unit_stage_ceiling() -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    session = FakeSession([frame] * 24)
    executor = BuilderDeploymentExecutor(
        session,
        zones=StubZones((Point(700, 300),)),
        cards=StubCards((Point(300, 800),)),
        stage_validator=lambda current, stage: True,
    )

    with pytest.raises(BuilderDeploymentSafetyError, match="input ceiling"):
        executor.deploy_remaining(frame, stage=1, token=FakeToken(), allow_empty=False)

    assert len(session.actions) == 24
    assert session.capture_count == 24
