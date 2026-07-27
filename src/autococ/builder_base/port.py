"""Fail-closed Builder Base device operations."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from autococ.adb.session import DeviceSession
from autococ.builder_base.deployment import (
    BUILDER_EXCLUSIONS,
    BuilderDeploymentExecutor,
    BuilderDeploymentSafetyError,
    decode_verified_png,
    point_in_rect,
)
from autococ.builder_base.models import BuilderObservation, BuilderScene
from autococ.builder_base.vision import BuilderBaseVision
from autococ.config.models import BuilderBaseSettings
from autococ.controller import CancellationToken, CancelledError
from autococ.vision.geometry import Point, ScreenGeometry

if TYPE_CHECKING:
    from autococ.builder_base.engine import BattleOutcome

POLL_INTERVAL_S = 2.0
HOME_TIMEOUT_S = 30.0
MATCH_MENU_TIMEOUT_S = 30.0
OPPONENT_TIMEOUT_S = 60.0
BATTLE_TIMEOUT_S = 240.0
RESULT_TIMEOUT_S = 30.0
MIN_SCENE_CONFIDENCE = 0.90
MIN_DAMAGE_CONFIDENCE = 0.90
_REFERENCE_WIDTH = 1600
_REFERENCE_HEIGHT = 900


class SafetyStop(RuntimeError):
    """A Builder Base scene or input precondition was not safely confirmed."""


class DeviceInput(Protocol):
    def capture_png(self) -> bytes: ...

    def tap_observed(
        self,
        token: CancellationToken,
        x: int,
        y: int,
        *,
        observation_generation: int,
    ) -> bool: ...


class VisionInput(Protocol):
    def observe(self, frame: NDArray[np.uint8]) -> BuilderObservation: ...


class DeploymentInput(Protocol):
    def deploy_remaining(
        self,
        frame: NDArray[np.uint8],
        *,
        stage: Literal[1, 2],
        token: CancellationToken,
        allow_empty: bool,
        deadline: float | None = None,
    ) -> int: ...


@dataclass(slots=True)
class _BattleMonitorState:
    deadline: float
    next_ability_deadline: float
    ability_attempts: int = 0


class BuilderBaseDevicePort:
    """Send Builder Base input only through a confirmed observation."""

    def __init__(
        self,
        session: DeviceSession,
        vision: BuilderBaseVision,
        executor: BuilderDeploymentExecutor,
        settings: BuilderBaseSettings,
        *,
        min_scene_confidence: float = MIN_SCENE_CONFIDENCE,
        clock: Callable[[], float] = monotonic,
        battle_timeout_s: float | None = None,
    ) -> None:
        if (
            isinstance(min_scene_confidence, bool)
            or not isinstance(min_scene_confidence, (int, float))
            or not math.isfinite(min_scene_confidence)
            or not MIN_SCENE_CONFIDENCE <= min_scene_confidence <= 1.0
        ):
            raise ValueError(
                f"min_scene_confidence must be between {MIN_SCENE_CONFIDENCE} and 1.0"
            )
        configured_battle_timeout = (
            BATTLE_TIMEOUT_S if battle_timeout_s is None else battle_timeout_s
        )
        if (
            isinstance(configured_battle_timeout, bool)
            or not isinstance(configured_battle_timeout, (int, float))
            or not math.isfinite(configured_battle_timeout)
            or configured_battle_timeout <= 0.0
        ):
            raise ValueError("battle_timeout_s must be positive and finite")
        self._session = cast(DeviceInput, session)
        self._vision = cast(VisionInput, vision)
        self._executor = cast(DeploymentInput, executor)
        self._min_scene_confidence = min_scene_confidence
        self._clock = clock
        self._battle_timeout_s = float(configured_battle_timeout)
        self._ability_first_delay_s = _setting_float(settings, "ability_first_delay_s", 10.0)
        self._ability_interval_s = _setting_float(settings, "ability_interval_s", 15.0)
        self._ability_max_uses = _setting_int(settings, "ability_max_uses", 8)
        self._two_stage_enabled = settings.two_stage_enabled
        self._skipped_ability_attempts = 0
        self._battle_state: _BattleMonitorState | None = None

    @property
    def skipped_ability_attempts(self) -> int:
        """Number of due ability attempts withheld for lack of a safe center."""
        return self._skipped_ability_attempts

    def observe(self, token: CancellationToken) -> BuilderObservation:
        token.checkpoint()
        return self._observe_frame()[0]

    def scene_is_confirmed(self, observation: BuilderObservation) -> bool:
        return (
            observation.scene is not BuilderScene.UNKNOWN
            and observation.confidence >= self._min_scene_confidence
        )

    def open_attack(self, observation: BuilderObservation, token: CancellationToken) -> None:
        self._tap_for_scene(
            observation,
            BuilderScene.HOME,
            lambda candidate: candidate.attack_center,
            token,
            "attack",
        )

    def find_match(self, observation: BuilderObservation, token: CancellationToken) -> None:
        self._tap_for_scene(
            observation,
            BuilderScene.MATCH_MENU,
            lambda candidate: candidate.find_center,
            token,
            "find match",
        )

    def use_ability(
        self,
        observation: BuilderObservation,
        token: CancellationToken,
        *,
        deadline: float | None = None,
    ) -> bool:
        if observation.scene not in (BuilderScene.BATTLE, BuilderScene.STAGE2_BATTLE):
            raise SafetyStop("Expected confirmed active battle scene")
        self._require_trusted(observation, "active battle")
        self._validate_center(observation.ability_center, observation, "ability")
        while True:
            self._require_battle_deadline(deadline)
            observation_generation = token.checkpoint_generation()
            self._require_battle_deadline(deadline)
            current = self._observe_frame()[0]
            if current.scene is not observation.scene:
                raise SafetyStop("Expected confirmed active battle scene")
            self._require_trusted(current, "active battle")
            if self._tap_center(
                current,
                current.ability_center,
                token,
                "ability",
                deadline=deadline,
                observation_generation=observation_generation,
            ):
                return True

    def return_home(self, observation: BuilderObservation, token: CancellationToken) -> None:
        self._tap_for_scene(
            observation,
            BuilderScene.RESULT,
            lambda candidate: candidate.return_center,
            token,
            "return home",
        )

    def deploy(self, token: CancellationToken, *, stage: Literal[1, 2]) -> None:
        if stage not in (1, 2):
            raise SafetyStop("Builder Base deployment stage must be 1 or 2")
        deadline = self._state_for_stage(2).deadline if stage == 2 else None
        self._require_battle_deadline(deadline)
        token.checkpoint()
        self._require_battle_deadline(deadline)
        observation, frame = self._observe_frame()
        self._require_battle_deadline(deadline)
        expected = BuilderScene.STAGE1_PREP if stage == 1 else BuilderScene.STAGE2_BATTLE
        self._require_scene(observation, expected)
        if stage == 2 and not self._is_second_stage_ready(observation):
            raise SafetyStop("Expected confirmed full damage before second-stage deployment")
        try:
            self._executor.deploy_remaining(
                frame,
                stage=stage,
                token=token,
                allow_empty=stage == 2,
                deadline=deadline,
            )
        except (CancelledError, SafetyStop):
            raise
        except Exception as error:
            raise SafetyStop("Validated Builder Base deployment could not be executed") from error

    def wait_for_scene(
        self,
        token: CancellationToken,
        expected: BuilderScene,
        *,
        timeout_s: float,
        interval_s: float = POLL_INTERVAL_S,
    ) -> BuilderObservation:
        if timeout_s <= 0.0 or interval_s <= 0.0:
            raise ValueError("Polling timeout and interval must be positive")
        deadline = self._clock() + timeout_s
        while True:
            if self._clock() >= deadline:
                raise SafetyStop(f"Timed out waiting for {expected.value}")
            observation = self.observe(token)
            now = self._clock()
            if now >= deadline:
                raise SafetyStop(f"Timed out waiting for {expected.value}")
            if observation.scene is expected and self.scene_is_confirmed(observation):
                return observation
            delay = min(interval_s, deadline - now)
            token.wait(delay)

    def monitor_battle(
        self, token: CancellationToken, *, stage: Literal[1, 2]
    ) -> BattleOutcome:
        from autococ.builder_base.engine import BattleOutcome

        if stage not in (1, 2):
            raise SafetyStop("Builder Base battle stage must be 1 or 2")
        state = self._state_for_stage(stage)
        while True:
            if self._clock() >= state.deadline:
                raise SafetyStop("Timed out waiting for Builder Base battle progress")
            observation = self.observe(token)
            now = self._clock()
            if now >= state.deadline:
                raise SafetyStop("Timed out waiting for Builder Base battle progress")
            if observation.scene is BuilderScene.RESULT and self.scene_is_confirmed(observation):
                self._battle_state = None
                return BattleOutcome.RESULT
            if stage == 1 and self._two_stage_enabled and self._is_second_stage_ready(observation):
                return BattleOutcome.SECOND_STAGE

            if (
                state.ability_attempts < self._ability_max_uses
                and now >= state.next_ability_deadline
            ):
                state.ability_attempts += 1
                if self._can_attempt_ability(observation, stage=stage):
                    if observation.ability_center is None:
                        self._skipped_ability_attempts += 1
                    else:
                        self.use_ability(
                            observation,
                            token,
                            deadline=state.deadline,
                        )
                state.next_ability_deadline = self._clock() + self._ability_interval_s
                continue

            until_ability = (
                state.next_ability_deadline - now
                if state.ability_attempts < self._ability_max_uses
                else float("inf")
            )
            delay = min(POLL_INTERVAL_S, state.deadline - now, until_ability)
            if delay <= 0.0:
                continue
            token.wait(delay)

    def _tap_for_scene(
        self,
        observation: BuilderObservation,
        expected: BuilderScene,
        center_for: Callable[[BuilderObservation], Point | None],
        token: CancellationToken,
        role: str,
    ) -> None:
        self._require_scene(observation, expected)
        self._validate_center(center_for(observation), observation, role)
        while True:
            observation_generation = token.checkpoint_generation()
            current = self._observe_frame()[0]
            self._require_scene(current, expected)
            if self._tap_center(
                current,
                center_for(current),
                token,
                role,
                observation_generation=observation_generation,
            ):
                return

    def _tap_center(
        self,
        observation: BuilderObservation,
        center: Point | None,
        token: CancellationToken,
        role: str,
        *,
        deadline: float | None = None,
        observation_generation: int,
    ) -> bool:
        self._validate_center(center, observation, role)
        if deadline is not None and self._clock() >= deadline:
            raise SafetyStop("Timed out waiting for Builder Base battle progress")
        assert center is not None
        return self._session.tap_observed(
            token,
            center.x,
            center.y,
            observation_generation=observation_generation,
        )

    @staticmethod
    def _validate_center(
        center: Point | None,
        observation: BuilderObservation,
        role: str,
    ) -> None:
        if center is None or not BuilderBaseDevicePort._in_viewport(center, observation):
            raise SafetyStop(f"No safe matched center for {role}")
        geometry = ScreenGeometry(_REFERENCE_WIDTH, _REFERENCE_HEIGHT)
        exclusions = (
            geometry.rect_to_device(
                exclusion,
                width=observation.viewport.width,
                height=observation.viewport.height,
            )
            for exclusion in BUILDER_EXCLUSIONS
        )
        if any(point_in_rect(exclusion, center) for exclusion in exclusions):
            raise SafetyStop(f"Matched center for {role} overlaps excluded Builder UI")

    def _require_scene(self, observation: BuilderObservation, expected: BuilderScene) -> None:
        if observation.scene is not expected:
            raise SafetyStop(f"Expected confirmed {expected.value} scene")
        self._require_trusted(observation, expected.value)

    def _require_trusted(self, observation: BuilderObservation, label: str) -> None:
        if not self.scene_is_confirmed(observation):
            raise SafetyStop(f"Expected confirmed {label} scene")

    def _observe_frame(self) -> tuple[BuilderObservation, NDArray[np.uint8]]:
        try:
            frame = decode_verified_png(self._session.capture_png())
        except (BuilderDeploymentSafetyError, RuntimeError, ValueError) as error:
            raise SafetyStop(f"Invalid Builder Base screenshot: {error}") from error
        return self._vision.observe(frame), frame

    @staticmethod
    def _in_viewport(point: Point, observation: BuilderObservation) -> bool:
        return (
            0 <= point.x < observation.viewport.width
            and 0 <= point.y < observation.viewport.height
        )

    @staticmethod
    def _is_second_stage_ready(observation: BuilderObservation) -> bool:
        return observation_confirms_deployment_stage(
            observation,
            2,
            min_scene_confidence=MIN_SCENE_CONFIDENCE,
        )

    def _can_attempt_ability(
        self, observation: BuilderObservation, *, stage: Literal[1, 2]
    ) -> bool:
        expected = BuilderScene.BATTLE if stage == 1 else BuilderScene.STAGE2_BATTLE
        return self.scene_is_confirmed(observation) and observation.scene is expected

    def _state_for_stage(self, stage: Literal[1, 2]) -> _BattleMonitorState:
        if stage == 1 or self._battle_state is None:
            now = self._clock()
            self._battle_state = _BattleMonitorState(
                deadline=now + self._battle_timeout_s,
                next_ability_deadline=now + self._ability_first_delay_s,
            )
        state = self._battle_state
        assert state is not None
        return state

    def _require_battle_deadline(self, deadline: float | None) -> None:
        if deadline is not None and self._clock() >= deadline:
            raise SafetyStop("Timed out waiting for Builder Base battle progress")


def observation_confirms_deployment_stage(
    observation: BuilderObservation,
    stage: Literal[1, 2],
    *,
    min_scene_confidence: float = MIN_SCENE_CONFIDENCE,
) -> bool:
    expected = BuilderScene.STAGE1_PREP if stage == 1 else BuilderScene.STAGE2_BATTLE
    if observation.scene is not expected or observation.confidence < min_scene_confidence:
        return False
    return stage == 1 or (
        observation.damage_percent is not None
        and observation.damage_percent >= 100
        and observation.damage_confidence >= MIN_DAMAGE_CONFIDENCE
    )


def _setting_float(settings: BuilderBaseSettings, name: str, default: float) -> float:
    value = getattr(settings, name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be positive")
    return float(value)


def _setting_int(settings: BuilderBaseSettings, name: str, default: int) -> int:
    value = getattr(settings, name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


__all__ = [
    "BATTLE_TIMEOUT_S",
    "BuilderBaseDevicePort",
    "HOME_TIMEOUT_S",
    "MATCH_MENU_TIMEOUT_S",
    "MIN_SCENE_CONFIDENCE",
    "OPPONENT_TIMEOUT_S",
    "POLL_INTERVAL_S",
    "RESULT_TIMEOUT_S",
    "SafetyStop",
    "observation_confirms_deployment_stage",
]
