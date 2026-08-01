from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import cv2
import numpy as np
import pytest

from autococ.adb.gestures import GestureEvent, GestureObserver
from autococ.config.models import MainVillageSettings
from autococ.controller import CancelledError
from autococ.deployment.executor import DeploymentSafetyError
from autococ.deployment.models import DeploymentProgram, Direction
from autococ.events import BotState, EventBus
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    ResultResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.port import MainVillageDevicePort, SafetyStop
from autococ.vision.geometry import Point


@dataclass
class FakeToken:
    cancelled: bool = False
    cancel_after_wait: bool = False
    cancel_after_wait_count: int | None = None
    waits: list[float] = field(default_factory=list)
    generation: int = 0

    def checkpoint(self) -> None:
        if self.cancelled:
            raise CancelledError("cancelled")

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)
        self.cancelled = self.cancel_after_wait or (
            self.cancel_after_wait_count == len(self.waits)
        )

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return self.generation


@dataclass
class FakeSession:
    frames: deque[bytes]
    serial: str = "127.0.0.1:16384"
    taps: list[tuple[int, int]] = field(default_factory=list)
    pinches: list[tuple[int, int]] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)
    backs: int = 0
    capture_errors: deque[BaseException | None] = field(default_factory=deque)
    pinch_errors: deque[BaseException | None] = field(default_factory=deque)
    gesture_events: deque[tuple[GestureEvent, ...]] = field(default_factory=deque)

    def capture_png(self) -> bytes:
        self.operations.append("capture")
        if self.capture_errors:
            error = self.capture_errors.popleft()
            if error is not None:
                raise error
        return self.frames.popleft()

    def pinch_in(
        self,
        token: FakeToken,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None:
        token.checkpoint()
        self.pinches.append((percent, steps))
        self.operations.append("pinch")
        if self.gesture_events:
            for event in self.gesture_events.popleft():
                if observer is not None:
                    observer(event)
        if self.pinch_errors:
            error = self.pinch_errors.popleft()
            if error is not None:
                raise error

    def tap(self, token: FakeToken, x: int, y: int) -> None:
        token.checkpoint()
        self.taps.append((x, y))

    def press_back(self, token: FakeToken) -> None:
        token.checkpoint()
        self.backs += 1


class FakeVision:
    def __init__(
        self,
        observations: dict[bytes, MainObservation],
        errors: dict[bytes, BaseException] | None = None,
        result_resources: dict[bytes, ResultResources] | None = None,
    ) -> None:
        self._observations = observations
        self._errors = errors or {}
        self._result_resources = result_resources or {}
        self.observe_calls: list[bytes] = []
        self.result_resource_calls: list[bytes] = []

    def observe(self, png: bytes) -> MainObservation:
        self.observe_calls.append(png)
        if png in self._errors:
            raise self._errors[png]
        return self._observations[png]

    def read_result_resources(self, png: bytes) -> ResultResources:
        self.result_resource_calls.append(png)
        return self._result_resources[png]


class FakeCatalog:
    def __init__(self) -> None:
        self.builtin_calls: list[tuple[str, Direction]] = []
        self.custom_calls: list[tuple[str, str, Direction, str | None]] = []

    def load_builtin(self, name: str, direction: Direction) -> DeploymentProgram:
        self.builtin_calls.append((name, direction))
        return program()

    def load_custom(
        self,
        path: object,
        combo_id: str,
        *,
        direction: Direction,
        coordinate_profile: str | None,
    ) -> DeploymentProgram:
        self.custom_calls.append((str(path), combo_id, direction, coordinate_profile))
        return program()


@dataclass
class FakeExecutor:
    operations: list[str]
    calls: list[tuple[DeploymentProgram, tuple[int, int]]] = field(default_factory=list)
    observer: Callable[[str], None] | None = None
    event_observer: Callable[[str, Mapping[str, object]], None] | None = None
    error: Exception | None = None
    dynamic_frame_allow_opponent: bool | None = None

    def execute(
        self,
        candidate: DeploymentProgram,
        frame: np.ndarray,
        token: FakeToken,
        action_observer: Callable[[str], None] | None = None,
        event_observer: Callable[[str, Mapping[str, object]], None] | None = None,
        battle_frame_provider: Callable[..., tuple[np.ndarray, int]] | None = None,
    ) -> None:
        token.checkpoint()
        self.operations.append("execute")
        self.observer = action_observer
        self.event_observer = event_observer
        self.calls.append((candidate, (frame.shape[1], frame.shape[0])))
        if self.dynamic_frame_allow_opponent is not None:
            assert battle_frame_provider is not None
            try:
                battle_frame_provider(
                    token,
                    allow_opponent=self.dynamic_frame_allow_opponent,
                )
            except DeploymentSafetyError as error:
                if event_observer is not None:
                    event_observer("deployment_safety_failed", {"reason": str(error)})
                raise
        if self.error is not None:
            raise self.error


def program() -> DeploymentProgram:
    return DeploymentProgram.model_validate(
        {"name": "test", "actions": [{"type": "delay", "time_ms": 1}]}
    )


def frame(seed: int) -> bytes:
    image = np.full((90, 160, 3), seed, dtype=np.uint8)
    encoded, png = cv2.imencode(".png", image)
    assert encoded
    return png.tobytes()


def observation(
    scene: MainScene,
    *,
    confidence: float = 0.95,
    centers: dict[str, Point] | None = None,
    find_match_available: bool = True,
    find_match_disabled: bool = False,
    resources: OpponentResources | None = None,
) -> MainObservation:
    return MainObservation(
        scene_observation=SceneObservation(scene, confidence),
        resources=resources or OpponentResources.unreadable(),
        viewport=Viewport(width=160, height=90),
        action_centers=MappingProxyType(centers or {}),
        find_match_available=find_match_available,
        find_match_disabled=find_match_disabled,
    )


def port_for(
    scripted: list[tuple[bytes, MainObservation]],
    *,
    settings: MainVillageSettings | None = None,
    vision_errors: dict[bytes, BaseException] | None = None,
    result_resources: dict[bytes, ResultResources] | None = None,
) -> tuple[MainVillageDevicePort, FakeSession, FakeCatalog, FakeExecutor, EventBus]:
    frames = deque(item[0] for item in scripted)
    vision = FakeVision(dict(scripted), vision_errors, result_resources)
    session = FakeSession(frames)
    catalog = FakeCatalog()
    executor = FakeExecutor(session.operations)
    events = EventBus()
    return (
        MainVillageDevicePort(
            session,
            vision,
            catalog,
            executor,
            settings or MainVillageSettings(),
            Direction.TOP_RIGHT,
            events,
        ),
        session,
        catalog,
        executor,
        events,
    )


def test_read_result_resources_uses_one_confirmed_result_capture_only() -> None:
    png = frame(91)
    opponent_values = OpponentResources(900_001, 900_002, 9_003, confidence=0.99)
    actual = ResultResources(123_456, 234_567, 3_456, confidence=0.93)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.RESULT, resources=opponent_values))],
        result_resources={png: actual},
    )
    vision = port._vision

    result = port.read_result_resources(FakeToken())

    assert result == actual
    assert result.gold != opponent_values.gold
    assert session.operations == ["capture"]
    assert vision.observe_calls == [png]
    assert vision.result_resource_calls == [png]


def test_read_result_resources_retries_a_transient_unreadable_result() -> None:
    animated_png = frame(91)
    stable_png = frame(92)
    unreadable = ResultResources.unreadable(confidence=0.81)
    actual = ResultResources(123_456, 234_567, 3_456, confidence=0.93)
    port, session, _, _, _ = port_for(
        [
            (animated_png, observation(MainScene.RESULT)),
            (stable_png, observation(MainScene.RESULT)),
        ],
        result_resources={animated_png: unreadable, stable_png: actual},
    )
    token = FakeToken()

    result = port.read_result_resources(token)

    assert result == actual
    assert session.operations == ["capture", "capture"]
    assert token.waits == [0.5]
    assert port._vision.observe_calls == [animated_png, stable_png]
    assert port._vision.result_resource_calls == [animated_png, stable_png]


def test_unreadable_result_never_falls_back_to_observed_opponent_resources() -> None:
    png = frame(93)
    opponent_values = OpponentResources(900_001, 900_002, 9_003, confidence=0.99)
    unreadable = ResultResources.unreadable(confidence=0.41)
    port, _, _, _, _ = port_for(
        [(png, observation(MainScene.RESULT, resources=opponent_values))] * 4,
        result_resources={png: unreadable},
    )

    result = port.read_result_resources(FakeToken())

    assert result == unreadable
    assert not result.is_readable


@pytest.mark.parametrize(
    ("scene", "confidence"),
    [(MainScene.HOME, 0.99), (MainScene.RESULT, 0.84)],
)
def test_read_result_resources_rejects_unconfirmed_result_before_ocr(
    scene: MainScene,
    confidence: float,
) -> None:
    png = frame(92)
    port, session, _, _, _ = port_for(
        [(png, observation(scene, confidence=confidence))],
        result_resources={png: ResultResources(1, 2, 3, confidence=1.0)},
    )
    vision = port._vision

    with pytest.raises(SafetyStop, match="confirmed result"):
        port.read_result_resources(FakeToken())

    assert session.operations == ["capture"]
    assert vision.observe_calls == [png]
    assert vision.result_resource_calls == []


def test_home_clicks_only_its_matched_attack_center() -> None:
    png = frame(1)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.HOME, centers={"home_attack": Point(31, 41)}))]
    )

    port.open_attack(FakeToken())

    assert session.taps == [(31, 41)]


def test_match_menu_clicks_only_its_matched_find_center() -> None:
    png = frame(2)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.MATCH_MENU, centers={"match_find": Point(32, 42)}))]
    )

    assert port.find_match(FakeToken())
    assert session.taps == [(32, 42)]
    assert session.backs == 0


def test_confirmed_disabled_find_uses_typed_back_only_from_match_menu() -> None:
    png = frame(3)
    port, session, _, _, _ = port_for(
        [
            (
                png,
                observation(
                    MainScene.MATCH_MENU,
                    centers={},
                    find_match_available=False,
                    find_match_disabled=True,
                ),
            )
        ]
    )

    assert not port.find_match(FakeToken())
    assert session.taps == []
    assert session.backs == 1


def test_match_menu_without_a_confirmed_find_state_fails_closed_without_back() -> None:
    png = frame(31)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.MATCH_MENU, centers={}, find_match_available=False))]
    )

    with pytest.raises(SafetyStop, match="Find-a-Match"):
        port.find_match(FakeToken())

    assert session.taps == []
    assert session.backs == 0


def test_rejected_opponent_clicks_only_its_matched_next_center() -> None:
    png = frame(4)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.OPPONENT, centers={"opponent_next": Point(33, 43)}))]
    )

    port.skip_opponent(FakeToken())

    assert session.taps == [(33, 43)]


def test_deploy_zooms_twice_settles_recaptures_then_executes() -> None:
    before = frame(5)
    after = frame(6)
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    token = FakeToken()
    session.gesture_events.extend(
        (
            (
                GestureEvent("attempt_starting", session.serial, 1),
                GestureEvent("connection_starting", session.serial, 1),
                GestureEvent("connection_completed", session.serial, 1, 18.0),
                GestureEvent("attempt_completed", session.serial, 1, 32.0),
            ),
            (
                GestureEvent("attempt_starting", session.serial, 1),
                GestureEvent("attempt_completed", session.serial, 1, 15.0),
            ),
        )
    )

    port.deploy(token)

    assert session.pinches == [(80, 10), (80, 10)]
    assert token.waits[:2] == [0.35, 1.0]
    assert session.operations == ["capture", "pinch", "pinch", "capture", "execute"]
    assert session.taps == []
    assert catalog.builtin_calls == [("electro_dragon", Direction.TOP_RIGHT)]
    assert executor.calls == [(program(), (160, 90))]
    assert executor.observer is not None
    executor.observer("siege")
    assert executor.event_observer is not None
    executor.event_observer("spell_detected", {"spell_name": "haste_spell.png", "drop_number": 1})
    published = events.drain()
    assert [event.message for event in published] == [
        "Main Village zoom_started",
        "Main Village u2_attempt_starting",
        "Main Village u2_connection_starting",
        "Main Village u2_connection_completed",
        "Main Village u2_attempt_completed",
        "Main Village u2_attempt_starting",
        "Main Village u2_attempt_completed",
        "Main Village zoom_completed",
        "Main Village post_zoom_confirmed",
        "Main Village deployment_category",
        "Main Village spell_detected",
    ]
    assert published[0].details["serial"] == session.serial
    assert published[3].details == {
        "phase": "u2_connection_completed",
        "serial": session.serial,
        "attempt": 1,
        "elapsed_ms": 18.0,
    }
    assert published[8].details == {
        "phase": "post_zoom_confirmed",
        "serial": session.serial,
        "scene": MainScene.OPPONENT.value,
    }
    assert published[9].details["category"] == "siege"
    assert published[10].details == {
        "phase": "spell_detected",
        "spell_name": "haste_spell.png",
        "drop_number": 1,
    }


def test_active_battle_loads_explicit_direction_and_executes_validated_program() -> None:
    before = frame(55)
    after = frame(56)
    port, session, catalog, executor, _ = port_for(
        [
            (before, observation(MainScene.BATTLE)),
            (after, observation(MainScene.BATTLE)),
        ]
    )

    port.deploy(FakeToken())

    assert session.taps == []
    assert catalog.builtin_calls == [("electro_dragon", Direction.TOP_RIGHT)]
    assert executor.calls == [(program(), (160, 90))]


@pytest.mark.parametrize("scene", [MainScene.RESULT, MainScene.UNKNOWN])
@pytest.mark.parametrize(
    ("dynamic_action", "allow_opponent"),
    [("spells", True), ("hero_abilities", False)],
)
def test_dynamic_capture_rejects_same_size_non_battle_frames_without_dependent_taps(
    scene: MainScene,
    dynamic_action: str,
    allow_opponent: bool,
) -> None:
    before = frame(80)
    post_zoom = frame(81)
    unsafe_fresh = frame(82)
    port, session, _, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (post_zoom, observation(MainScene.OPPONENT)),
            (unsafe_fresh, observation(scene)),
        ]
    )
    executor.dynamic_frame_allow_opponent = allow_opponent

    with pytest.raises(SafetyStop, match="confirmed battle"):
        port.deploy(FakeToken())

    assert session.taps == [], dynamic_action
    failure = events.drain()[-1]
    assert failure.message == "Main Village deployment_safety_failed"
    assert failure.details["reason"] == (
        f"Fresh deployment frame is not a confirmed battle scene: {scene.value}"
    )


def test_deployment_safety_error_keeps_the_safe_cause_without_device_input() -> None:
    before = frame(58)
    after = frame(59)
    port, session, _, executor, _ = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    executor.error = DeploymentSafetyError("Missing or low-confidence deployment icon: dragon.png")

    with pytest.raises(
        SafetyStop,
        match="^Validated deployment could not be executed: "
        "Missing or low-confidence deployment icon: dragon\\.png$",
    ):
        port.deploy(FakeToken())

    assert session.taps == []
    assert session.backs == 0


def test_untrusted_post_zoom_scene_fails_before_executor_or_map_taps() -> None:
    before = frame(7)
    after = frame(8)
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.HOME)),
        ]
    )

    with pytest.raises(
        SafetyStop,
        match=r"xác nhận cảnh sau thu nhỏ.*127\.0\.0\.1:16384",
    ):
        port.deploy(FakeToken())

    assert catalog.builtin_calls == []
    assert executor.calls == []
    assert session.taps == []
    failure = events.drain()[-1]
    assert failure.state is BotState.ERROR
    assert failure.message == "Main Village post_zoom_scene_failed"
    assert failure.details == {
        "phase": "post_zoom_scene_failed",
        "serial": session.serial,
        "scene": MainScene.HOME.value,
    }


def test_final_zoom_failure_publishes_error_and_raises_serial_specific_safety_stop() -> None:
    before = frame(70)
    after = frame(71)
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    session.pinch_errors.extend((None, RuntimeError("raw native zoom trace")))

    with pytest.raises(
        SafetyStop,
        match=r"thu nhỏ cuối cùng.*127\.0\.0\.1:16384",
    ):
        port.deploy(FakeToken())

    failure = events.drain()[-1]
    assert failure.state is BotState.ERROR
    assert failure.message == "Main Village final_zoom_failed"
    assert failure.details == {
        "phase": "final_zoom_failed",
        "serial": session.serial,
    }
    assert "raw native zoom trace" not in str(failure)
    assert catalog.builtin_calls == []
    assert executor.calls == []


def test_post_zoom_capture_failure_is_published_and_wrapped_by_stage() -> None:
    before = frame(72)
    after = frame(73)
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    session.capture_errors.extend((None, RuntimeError("raw capture trace")))

    with pytest.raises(
        SafetyStop,
        match=r"chụp màn hình sau thu nhỏ.*127\.0\.0\.1:16384",
    ):
        port.deploy(FakeToken())

    failure = events.drain()[-1]
    assert failure.state is BotState.ERROR
    assert failure.message == "Main Village post_zoom_capture_failed"
    assert "raw capture trace" not in str(failure)
    assert catalog.builtin_calls == []
    assert executor.calls == []


def test_post_zoom_recognition_failure_is_published_and_wrapped_by_stage() -> None:
    before = frame(74)
    after = frame(75)
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ],
        vision_errors={after: RuntimeError("raw recognition trace")},
    )

    with pytest.raises(
        SafetyStop,
        match=r"nhận diện sau thu nhỏ.*127\.0\.0\.1:16384",
    ):
        port.deploy(FakeToken())

    failure = events.drain()[-1]
    assert failure.state is BotState.ERROR
    assert failure.message == "Main Village post_zoom_recognition_failed"
    assert "raw recognition trace" not in str(failure)
    assert catalog.builtin_calls == []
    assert executor.calls == []


def test_post_zoom_decode_failure_is_published_and_wrapped_by_stage() -> None:
    before = frame(76)
    undecodable = b"not a decodable image"
    port, session, catalog, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (undecodable, observation(MainScene.BATTLE)),
        ]
    )

    with pytest.raises(
        SafetyStop,
        match=r"giải mã ảnh sau thu nhỏ.*127\.0\.0\.1:16384",
    ):
        port.deploy(FakeToken())

    failure = events.drain()[-1]
    assert failure.state is BotState.ERROR
    assert failure.message == "Main Village post_zoom_decode_failed"
    assert failure.details == {
        "phase": "post_zoom_decode_failed",
        "serial": session.serial,
    }
    assert catalog.builtin_calls == []
    assert executor.calls == []


def test_cancellation_from_zoom_propagates_unchanged_without_failure_event() -> None:
    before = frame(77)
    after = frame(78)
    port, session, _, executor, events = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    cancellation = CancelledError("stop now")
    session.pinch_errors.extend((None, cancellation))

    with pytest.raises(CancelledError) as caught:
        port.deploy(FakeToken())

    assert caught.value is cancellation
    assert all(event.state is not BotState.ERROR for event in events.drain())
    assert executor.calls == []


def test_cancellation_after_first_zoom_wait_stops_before_second_pinch() -> None:
    before = frame(9)
    after = frame(10)
    port, session, catalog, executor, _ = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    token = FakeToken(cancel_after_wait=True)

    with pytest.raises(RuntimeError, match="cancelled"):
        port.deploy(token)

    assert session.operations == ["capture", "pinch"]
    assert list(session.frames) == [after]
    assert catalog.builtin_calls == []
    assert executor.calls == []
    assert session.taps == []


def test_cancellation_after_final_zoom_wait_stops_before_post_zoom_capture() -> None:
    before = frame(11)
    after = frame(12)
    port, session, catalog, executor, _ = port_for(
        [
            (before, observation(MainScene.OPPONENT)),
            (after, observation(MainScene.OPPONENT)),
        ]
    )
    token = FakeToken(cancel_after_wait_count=2)

    with pytest.raises(RuntimeError, match="cancelled"):
        port.deploy(token)

    assert session.operations == ["capture", "pinch", "pinch"]
    assert list(session.frames) == [after]
    assert catalog.builtin_calls == []
    assert executor.calls == []
    assert session.taps == []


def test_low_confidence_active_battle_causes_zero_deployment_input() -> None:
    png = frame(56)
    port, session, catalog, executor, _ = port_for(
        [(png, observation(MainScene.BATTLE, confidence=0.84))]
    )

    with pytest.raises(SafetyStop, match="opponent or battle"):
        port.deploy(FakeToken())

    assert session.taps == []
    assert session.pinches == []
    assert session.backs == 0
    assert catalog.builtin_calls == []
    assert executor.calls == []


def test_trusted_home_causes_zero_deployment_input() -> None:
    png = frame(57)
    port, session, catalog, executor, _ = port_for([(png, observation(MainScene.HOME))])

    with pytest.raises(SafetyStop, match="opponent or battle"):
        port.deploy(FakeToken())

    assert session.taps == []
    assert session.pinches == []
    assert session.backs == 0
    assert catalog.builtin_calls == []
    assert catalog.custom_calls == []
    assert executor.calls == []


def test_result_clicks_only_its_matched_return_home_center() -> None:
    png = frame(6)
    port, session, _, _, _ = port_for(
        [(png, observation(MainScene.RESULT, centers={"result_return": Point(35, 45)}))]
    )

    port.return_home(FakeToken())

    assert session.taps == [(35, 45)]


def test_army_review_clicks_only_its_matched_attack_center() -> None:
    png = frame(61)
    port, session, _, _, _ = port_for(
        [
            (
                png,
                observation(
                    MainScene.ARMY_REVIEW,
                    centers={"army_attack": Point(36, 46)},
                ),
            )
        ]
    )

    port.confirm_army_attack(FakeToken())

    assert session.taps == [(36, 46)]


@pytest.mark.parametrize(
    "candidate",
    [
        observation(MainScene.ARMY_REVIEW, centers={}),
        observation(
            MainScene.ARMY_REVIEW,
            confidence=0.84,
            centers={"army_attack": Point(36, 46)},
        ),
        observation(
            MainScene.ARMY_REVIEW,
            centers={"army_attack": Point(160, 46)},
        ),
    ],
)
def test_army_review_without_a_safe_attack_center_causes_zero_input(
    candidate: MainObservation,
) -> None:
    png = frame(62)
    port, session, _, executor, _ = port_for([(png, candidate)])

    with pytest.raises(SafetyStop):
        port.confirm_army_attack(FakeToken())

    assert session.taps == []
    assert session.backs == 0
    assert executor.calls == []


@pytest.mark.parametrize(
    "method",
    ["open_attack", "find_match", "skip_opponent", "deploy", "return_home"],
)
def test_unknown_or_low_confidence_scene_causes_zero_input(method: str) -> None:
    png = frame(7)
    port, session, _, executor, _ = port_for(
        [(png, observation(MainScene.UNKNOWN, confidence=0.0))]
    )

    with pytest.raises(SafetyStop):
        getattr(port, method)(FakeToken())

    assert session.taps == []
    assert session.backs == 0
    assert executor.calls == []


def test_recognized_low_confidence_home_with_center_causes_zero_input() -> None:
    png = frame(32)
    port, session, _, executor, _ = port_for(
        [
            (
                png,
                observation(
                    MainScene.HOME,
                    confidence=0.84,
                    centers={"home_attack": Point(36, 46)},
                ),
            )
        ]
    )

    with pytest.raises(SafetyStop):
        port.open_attack(FakeToken())

    assert session.taps == []
    assert session.backs == 0
    assert executor.calls == []


def test_polling_wait_is_cancellation_aware_and_bounded() -> None:
    first = frame(8)
    second = frame(9)
    port, _, _, _, _ = port_for(
        [
            (first, observation(MainScene.MATCH_MENU)),
            (second, observation(MainScene.HOME, centers={"home_attack": Point(1, 1)})),
        ]
    )
    token = FakeToken()

    matched = port.wait_for_scene(token, MainScene.HOME, timeout_s=2.5)

    assert matched.scene is MainScene.HOME
    assert token.waits == [2.0]


def test_wait_for_scene_departure_ignores_stale_scene_until_trusted_transition() -> None:
    stale = frame(68)
    transition = frame(69)
    port, _, _, _, _ = port_for(
        [
            (stale, observation(MainScene.OPPONENT)),
            (transition, observation(MainScene.BATTLE)),
        ]
    )
    token = FakeToken()

    matched = port.wait_for_scene_departure(
        token,
        MainScene.OPPONENT,
        timeout_s=2.5,
    )

    assert matched.scene is MainScene.BATTLE
    assert token.waits == [2.0]


def test_wait_for_scene_departure_ignores_low_confidence_non_opponent() -> None:
    untrusted = frame(70)
    transition = frame(71)
    port, _, _, _, _ = port_for(
        [
            (untrusted, observation(MainScene.BATTLE, confidence=0.84)),
            (transition, observation(MainScene.MATCH_MENU)),
        ]
    )
    token = FakeToken()

    matched = port.wait_for_scene_departure(
        token,
        MainScene.OPPONENT,
        timeout_s=2.5,
    )

    assert matched.scene is MainScene.MATCH_MENU
    assert token.waits == [2.0]


def test_wait_for_scene_departure_cancellation_stops_before_the_next_capture() -> None:
    stale = frame(72)
    port, session, _, _, _ = port_for([(stale, observation(MainScene.OPPONENT))])
    token = FakeToken(cancel_after_wait=True)

    with pytest.raises(RuntimeError, match="cancelled"):
        port.wait_for_scene_departure(
            token,
            MainScene.OPPONENT,
            timeout_s=2.5,
        )

    assert token.waits == [2.0]
    assert list(session.frames) == []


def test_wait_for_scene_departure_timeout_has_bounded_waits() -> None:
    first = frame(73)
    second = frame(74)
    third = frame(75)
    port, _, _, _, _ = port_for(
        [
            (first, observation(MainScene.OPPONENT)),
            (second, observation(MainScene.OPPONENT)),
            (third, observation(MainScene.OPPONENT)),
        ]
    )
    token = FakeToken()

    with pytest.raises(SafetyStop, match="Timed out waiting for departure"):
        port.wait_for_scene_departure(
            token,
            MainScene.OPPONENT,
            timeout_s=3.0,
        )

    assert token.waits == [2.0, 1.0]


def test_polling_cancellation_stops_before_the_next_capture() -> None:
    first = frame(33)
    port, session, _, _, _ = port_for([(first, observation(MainScene.MATCH_MENU))])
    token = FakeToken(cancel_after_wait=True)

    with pytest.raises(RuntimeError, match="cancelled"):
        port.wait_for_any_scene(
            token,
            frozenset({MainScene.ARMY_REVIEW, MainScene.OPPONENT}),
            timeout_s=2.5,
        )

    assert token.waits == [2.0]
    assert list(session.frames) == []
    assert session.taps == []


def test_polling_timeout_is_a_safety_stop_with_bounded_waits() -> None:
    first = frame(10)
    second = frame(11)
    third = frame(12)
    port, _, _, _, _ = port_for(
        [
            (first, observation(MainScene.MATCH_MENU)),
            (second, observation(MainScene.MATCH_MENU)),
            (third, observation(MainScene.MATCH_MENU)),
        ]
    )
    token = FakeToken()

    with pytest.raises(SafetyStop, match="Timed out"):
        port.wait_for_scene(token, MainScene.HOME, timeout_s=3.0)

    assert token.waits == [2.0, 1.0]


@pytest.mark.parametrize("scene", [MainScene.ARMY_REVIEW, MainScene.OPPONENT])
def test_polling_returns_each_trusted_expected_scene(scene: MainScene) -> None:
    png = frame(63 if scene is MainScene.ARMY_REVIEW else 64)
    port, session, _, _, _ = port_for([(png, observation(scene))])

    matched = port.wait_for_any_scene(
        FakeToken(),
        frozenset({MainScene.ARMY_REVIEW, MainScene.OPPONENT}),
        timeout_s=2.5,
    )

    assert matched.scene is scene
    assert session.taps == []


def test_polling_unknown_frames_times_out_with_bounded_waits_and_no_input() -> None:
    first = frame(65)
    second = frame(66)
    third = frame(67)
    port, session, _, _, _ = port_for(
        [
            (first, observation(MainScene.UNKNOWN, confidence=0.0)),
            (second, observation(MainScene.UNKNOWN, confidence=0.0)),
            (third, observation(MainScene.UNKNOWN, confidence=0.0)),
        ]
    )
    token = FakeToken()

    with pytest.raises(SafetyStop, match="Timed out"):
        port.wait_for_any_scene(
            token,
            frozenset({MainScene.ARMY_REVIEW, MainScene.OPPONENT}),
            timeout_s=3.0,
        )

    assert token.waits == [2.0, 1.0]
    assert session.taps == []


@pytest.mark.parametrize(
    "expected",
    [frozenset(), frozenset({MainScene.UNKNOWN}), frozenset({MainScene.HOME, MainScene.UNKNOWN})],
)
def test_polling_rejects_empty_or_unknown_expected_scenes(
    expected: frozenset[MainScene],
) -> None:
    port, _, _, _, _ = port_for([])

    with pytest.raises(ValueError, match="Expected scenes"):
        port.wait_for_any_scene(FakeToken(), expected, timeout_s=2.5)


@pytest.mark.parametrize(
    ("timeout_s", "interval_s"),
    [
        (float("nan"), 2.0),
        (float("inf"), 2.0),
        (float("-inf"), 2.0),
        (2.5, float("nan")),
        (2.5, float("inf")),
        (2.5, float("-inf")),
    ],
)
def test_polling_rejects_non_finite_wait_bounds(
    timeout_s: float,
    interval_s: float,
) -> None:
    port, _, _, _, _ = port_for([])

    with pytest.raises(
        ValueError,
        match="Polling timeout and interval must be finite and positive",
    ):
        port.wait_for_any_scene(
            FakeToken(),
            frozenset({MainScene.HOME}),
            timeout_s=timeout_s,
            interval_s=interval_s,
        )
