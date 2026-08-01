"""Fail-closed, screenshot-driven Main Village device operations."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NoReturn, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.adb.gestures import GestureEvent, GestureObserver
from autococ.adb.session import DeviceSession
from autococ.config.models import MainVillageSettings
from autococ.controller import CancellationToken, CancelledError
from autococ.deployment.catalog import DeploymentCatalog
from autococ.deployment.executor import (
    BattleFrameProvider,
    DeploymentExecutor,
    DeploymentSafetyError,
)
from autococ.deployment.executor import CancellationToken as DeploymentCancellationToken
from autococ.deployment.models import DeploymentProgram, Direction
from autococ.events import BotEvent, BotState, EventBus
from autococ.main_village.models import MainObservation, MainScene, ResultResources
from autococ.main_village.vision import MainVillageVision
from autococ.vision.geometry import Point, Rect

MIN_SCENE_CONFIDENCE = 0.85
POLL_INTERVAL_S = 2.0
NAVIGATION_TIMEOUT_S = 30.0
OPPONENT_TIMEOUT_S = 45.0
BATTLE_RESULT_TIMEOUT_S = 240.0
RESULT_RESOURCE_READ_ATTEMPTS = 4
RESULT_RESOURCE_RETRY_INTERVAL_S = 0.5
MAX_OPPONENT_SKIPS = 100
ARMY_RECHECK_S = 15.0
ARMY_WAIT_TIMEOUT_S = 3600.0
MAIN_VILLAGE_GEM_EXCLUSIONS = (Rect(1500, 0, 1600, 100),)


class SafetyStop(RuntimeError):
    """A scene, input, or deployment safety precondition was not met."""


class DeviceInput(Protocol):
    serial: str

    def capture_png(self) -> bytes: ...

    def tap(self, token: CancellationToken, x: int, y: int) -> None: ...

    def pinch_in(
        self,
        token: CancellationToken,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None: ...

    def press_back(self, token: CancellationToken) -> None: ...


class VisionInput(Protocol):
    def observe(self, png: bytes) -> MainObservation: ...

    def read_result_resources(self, png: bytes) -> ResultResources: ...


class DeploymentCatalogInput(Protocol):
    def load_builtin(self, name: str, direction: Direction) -> DeploymentProgram: ...

    def load_custom(
        self,
        path: Path,
        combo_id: str,
        *,
        direction: Direction | None = None,
        coordinate_profile: str | None = None,
    ) -> DeploymentProgram: ...


class DeploymentExecutorInput(Protocol):
    def execute(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
        action_observer: Callable[[str], None] | None = None,
        event_observer: Callable[[str, Mapping[str, object]], None] | None = None,
        battle_frame_provider: BattleFrameProvider | None = None,
    ) -> None: ...


class MainVillageDevicePort:
    """Perform only scene-confirmed actions using centers supplied by vision."""

    def __init__(
        self,
        session: DeviceSession,
        vision: MainVillageVision,
        catalog: DeploymentCatalog,
        executor: DeploymentExecutor,
        settings: MainVillageSettings,
        direction: Direction,
        events: EventBus,
        *,
        coordinate_profile: str | None = None,
        min_scene_confidence: float = MIN_SCENE_CONFIDENCE,
    ) -> None:
        if not 0.0 <= min_scene_confidence <= 1.0:
            raise ValueError("min_scene_confidence must be between 0.0 and 1.0")
        self._session = cast(DeviceInput, session)
        self._vision = cast(VisionInput, vision)
        self._catalog = cast(DeploymentCatalogInput, catalog)
        self._executor = cast(DeploymentExecutorInput, executor)
        self._settings = settings
        self._direction = direction
        self._events = events
        self._coordinate_profile = coordinate_profile
        self._min_scene_confidence = min_scene_confidence

    def observe(self, token: CancellationToken) -> MainObservation:
        token.checkpoint()
        return self._vision.observe(self._session.capture_png())

    def read_result_resources(self, token: CancellationToken) -> ResultResources:
        result = ResultResources.unreadable()
        for attempt in range(RESULT_RESOURCE_READ_ATTEMPTS):
            token.checkpoint()
            png = self._session.capture_png()
            observation = self._vision.observe(png)
            self._require_scene(observation, MainScene.RESULT)
            result = self._vision.read_result_resources(png)
            if result.is_readable:
                return result
            if attempt + 1 < RESULT_RESOURCE_READ_ATTEMPTS:
                token.wait(RESULT_RESOURCE_RETRY_INTERVAL_S)
        return result

    def scene_is_confirmed(self, observation: MainObservation) -> bool:
        """Report whether this observation clears this port's confidence gate."""
        return self._is_trusted(observation)

    def open_attack(self, token: CancellationToken) -> None:
        self._tap_for_scene(token, MainScene.HOME, "home_attack")

    def find_match(self, token: CancellationToken) -> bool:
        observation = self.observe(token)
        self._require_scene(observation, MainScene.MATCH_MENU)
        if observation.find_match_available:
            self._tap_center(token, observation, "match_find")
            return True
        if not observation.find_match_disabled:
            raise SafetyStop("Find-a-Match state is not confirmed")
        token.checkpoint()
        self._session.press_back(token)
        return False

    def confirm_army_attack(self, token: CancellationToken) -> None:
        self._tap_for_scene(token, MainScene.ARMY_REVIEW, "army_attack")

    def skip_opponent(self, token: CancellationToken) -> None:
        self._tap_for_scene(token, MainScene.OPPONENT, "opponent_next")

    def deploy(self, token: CancellationToken) -> None:
        token.checkpoint()
        initial_png = self._session.capture_png()
        observation = self._vision.observe(initial_png)
        if (
            not self._is_trusted(observation)
            or observation.scene not in (MainScene.OPPONENT, MainScene.BATTLE)
        ):
            raise SafetyStop("Expected confirmed opponent or battle scene")

        self._publish("zoom_started", serial=self._session.serial)
        self._pinch_or_stop(token)
        token.wait(0.35)
        self._pinch_or_stop(token)
        token.wait(1.0)
        token.checkpoint()

        try:
            post_zoom_png = self._session.capture_png()
        except CancelledError:
            raise
        except Exception as error:
            self._raise_stage_failure(
                "post_zoom_capture_failed",
                "chụp màn hình sau thu nhỏ thất bại",
                cause=error,
            )
        try:
            post_zoom_observation = self._vision.observe(post_zoom_png)
        except CancelledError:
            raise
        except Exception as error:
            self._raise_stage_failure(
                "post_zoom_recognition_failed",
                "nhận diện sau thu nhỏ thất bại",
                cause=error,
            )
        if (
            not self._is_trusted(post_zoom_observation)
            or post_zoom_observation.scene not in (MainScene.OPPONENT, MainScene.BATTLE)
        ):
            self._raise_stage_failure(
                "post_zoom_scene_failed",
                "xác nhận cảnh sau thu nhỏ thất bại",
                scene=post_zoom_observation.scene.value,
            )
        self._publish(
            "zoom_completed",
            serial=self._session.serial,
            scene=post_zoom_observation.scene.value,
        )
        self._publish(
            "post_zoom_confirmed",
            serial=self._session.serial,
            scene=post_zoom_observation.scene.value,
        )

        try:
            frame = self._decode_frame(post_zoom_png)
        except CancelledError:
            raise
        except Exception as error:
            self._raise_stage_failure(
                "post_zoom_decode_failed",
                "giải mã ảnh sau thu nhỏ thất bại",
                cause=error,
            )
        try:
            program = self._load_program()
            self._executor.execute(
                program,
                frame,
                token,
                action_observer=lambda category: self._publish(
                    "deployment_category",
                    category=category,
                ),
                event_observer=lambda phase, details: self._publish(
                    phase,
                    **details,  # type: ignore[arg-type]
                ),
                battle_frame_provider=self._capture_battle_frame,
            )
        except CancelledError:
            raise
        except Exception as error:
            detail = str(error).strip() or type(error).__name__
            raise SafetyStop(f"Validated deployment could not be executed: {detail}") from error

    def _capture_battle_frame(
        self,
        token: DeploymentCancellationToken,
        *,
        allow_opponent: bool,
    ) -> tuple[NDArray[np.uint8], int]:
        observation_generation = token.checkpoint_generation()
        try:
            png = self._session.capture_png()
        except CancelledError:
            raise
        except Exception as error:
            raise DeploymentSafetyError("Fresh deployment frame capture failed") from error
        try:
            observation = self._vision.observe(png)
        except CancelledError:
            raise
        except Exception as error:
            raise DeploymentSafetyError(
                "Fresh deployment frame recognition failed"
            ) from error
        allowed_scenes = (
            (MainScene.BATTLE, MainScene.OPPONENT)
            if allow_opponent
            else (MainScene.BATTLE,)
        )
        if not self._is_trusted(observation) or observation.scene not in allowed_scenes:
            raise DeploymentSafetyError(
                "Fresh deployment frame is not a confirmed battle scene: "
                f"{observation.scene.value}"
            )
        try:
            frame = self._decode_frame(png)
        except CancelledError:
            raise
        except Exception as error:
            raise DeploymentSafetyError(
                "Fresh deployment frame could not be decoded safely"
            ) from error
        return frame, observation_generation

    def _pinch_or_stop(self, token: CancellationToken) -> None:
        try:
            self._session.pinch_in(
                token,
                percent=80,
                steps=10,
                observer=self._publish_gesture_event,
            )
        except CancelledError:
            raise
        except Exception as error:
            self._raise_stage_failure(
                "final_zoom_failed",
                "thu nhỏ cuối cùng thất bại",
                cause=error,
            )

    def _publish_gesture_event(self, event: GestureEvent) -> None:
        if event.elapsed_ms is None:
            self._publish(
                f"u2_{event.stage}",
                serial=event.serial,
                attempt=event.attempt,
            )
            return
        self._publish(
            f"u2_{event.stage}",
            serial=event.serial,
            attempt=event.attempt,
            elapsed_ms=event.elapsed_ms,
        )

    def _raise_stage_failure(
        self,
        phase: str,
        vietnamese_stage: str,
        *,
        cause: BaseException | None = None,
        **details: object,
    ) -> NoReturn:
        serial = self._session.serial
        self._publish(phase, state=BotState.ERROR, serial=serial, **details)
        failure = SafetyStop(f"Dừng an toàn: {vietnamese_stage} trên thiết bị {serial}")
        if cause is None:
            raise failure
        raise failure from cause

    def _publish(
        self,
        phase: str,
        *,
        state: BotState = BotState.RUNNING,
        **details: object,
    ) -> None:
        self._events.publish(
            BotEvent(
                state=state,
                message=f"Main Village {phase}",
                details={"phase": phase, **details},
            )
        )

    def return_home(self, token: CancellationToken) -> None:
        self._tap_for_scene(token, MainScene.RESULT, "result_return")

    def wait_for_scene(
        self,
        token: CancellationToken,
        expected: MainScene,
        *,
        timeout_s: float,
        interval_s: float = POLL_INTERVAL_S,
    ) -> MainObservation:
        return self.wait_for_any_scene(
            token,
            frozenset({expected}),
            timeout_s=timeout_s,
            interval_s=interval_s,
        )

    def wait_for_scene_departure(
        self,
        token: CancellationToken,
        scene: MainScene,
        *,
        timeout_s: float,
        interval_s: float = POLL_INTERVAL_S,
    ) -> MainObservation:
        if (
            not math.isfinite(timeout_s)
            or timeout_s <= 0.0
            or not math.isfinite(interval_s)
            or interval_s <= 0.0
        ):
            raise ValueError("Polling timeout and interval must be finite and positive")
        remaining = timeout_s
        while True:
            observation = self.observe(token)
            if self._is_trusted(observation) and observation.scene is not scene:
                return observation
            if remaining <= 0.0:
                raise SafetyStop(f"Timed out waiting for departure from {scene.value}")
            delay = min(interval_s, remaining)
            token.wait(delay)
            remaining -= delay

    def wait_for_any_scene(
        self,
        token: CancellationToken,
        expected: frozenset[MainScene],
        *,
        timeout_s: float,
        interval_s: float = POLL_INTERVAL_S,
    ) -> MainObservation:
        if not expected or MainScene.UNKNOWN in expected:
            raise ValueError("Expected scenes must be non-empty and exclude unknown")
        if (
            not math.isfinite(timeout_s)
            or timeout_s <= 0.0
            or not math.isfinite(interval_s)
            or interval_s <= 0.0
        ):
            raise ValueError("Polling timeout and interval must be finite and positive")
        remaining = timeout_s
        while True:
            observation = self.observe(token)
            if self._is_trusted(observation) and observation.scene in expected:
                return observation
            if remaining <= 0.0:
                expected_names = ", ".join(scene.value for scene in sorted(expected))
                raise SafetyStop(f"Timed out waiting for {expected_names}")
            delay = min(interval_s, remaining)
            token.wait(delay)
            remaining -= delay

    def _tap_for_scene(
        self,
        token: CancellationToken,
        scene: MainScene,
        center_role: str,
    ) -> None:
        observation = self.observe(token)
        self._require_scene(observation, scene)
        self._tap_center(token, observation, center_role)

    def _tap_center(
        self,
        token: CancellationToken,
        observation: MainObservation,
        center_role: str,
    ) -> None:
        point = observation.action_centers.get(center_role)
        if point is None or not self._in_viewport(point, observation):
            raise SafetyStop(f"No safe matched center for {center_role}")
        token.checkpoint()
        self._session.tap(token, point.x, point.y)

    def _require_scene(self, observation: MainObservation, expected: MainScene) -> None:
        if not self._is_trusted(observation) or observation.scene is not expected:
            raise SafetyStop(f"Expected confirmed {expected.value} scene")

    def _is_trusted(self, observation: MainObservation) -> bool:
        return (
            observation.scene is not MainScene.UNKNOWN
            and observation.scene_confidence >= self._min_scene_confidence
        )

    @staticmethod
    def _in_viewport(point: Point, observation: MainObservation) -> bool:
        return (
            0 <= point.x < observation.viewport.width
            and 0 <= point.y < observation.viewport.height
        )

    @staticmethod
    def _decode_frame(png: bytes) -> NDArray[np.uint8]:
        frame = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise SafetyStop("Screenshot must be a decodable non-empty PNG")
        return cast(NDArray[np.uint8], frame)

    def _load_program(self) -> DeploymentProgram:
        if self._settings.custom_combo_path is None:
            return self._catalog.load_builtin(self._settings.combo_name, self._direction)
        return self._catalog.load_custom(
            Path(self._settings.custom_combo_path),
            self._settings.combo_name,
            direction=self._direction,
            coordinate_profile=self._coordinate_profile,
        )
