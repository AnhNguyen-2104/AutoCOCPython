"""Fail-closed Builder Base device operations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from autococ.adb.session import DeviceSession
from autococ.builder_base.deployment import (
    BuilderDeploymentExecutor,
    BuilderDeploymentSafetyError,
    decode_verified_png,
)
from autococ.builder_base.models import BuilderObservation, BuilderScene
from autococ.builder_base.vision import BuilderBaseVision
from autococ.config.models import BuilderBaseSettings
from autococ.controller import CancellationToken, CancelledError
from autococ.vision.geometry import Point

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


class SafetyStop(RuntimeError):
    """A Builder Base scene or input precondition was not safely confirmed."""


class DeviceInput(Protocol):
    def capture_png(self) -> bytes: ...

    def tap(self, token: CancellationToken, x: int, y: int) -> None: ...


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
    ) -> int: ...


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
        self._session = cast(DeviceInput, session)
        self._vision = cast(VisionInput, vision)
        self._executor = cast(DeploymentInput, executor)
        self._min_scene_confidence = min_scene_confidence
        self._ability_first_delay_s = _setting_float(settings, "ability_first_delay_s", 10.0)
        self._ability_interval_s = _setting_float(settings, "ability_interval_s", 15.0)
        self._ability_max_uses = _setting_int(settings, "ability_max_uses", 8)
        self._two_stage_enabled = settings.two_stage_enabled
        self._skipped_ability_attempts = 0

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
            observation.attack_center,
            token,
            "attack",
        )

    def find_match(self, observation: BuilderObservation, token: CancellationToken) -> None:
        self._tap_for_scene(
            observation, BuilderScene.MATCH_MENU, observation.find_center, token, "find match"
        )

    def use_ability(self, observation: BuilderObservation, token: CancellationToken) -> bool:
        if observation.scene not in (BuilderScene.BATTLE, BuilderScene.STAGE2_BATTLE):
            raise SafetyStop("Expected confirmed active battle scene")
        self._require_trusted(observation, "active battle")
        self._tap_center(observation, observation.ability_center, token, "ability")
        return True

    def return_home(self, observation: BuilderObservation, token: CancellationToken) -> None:
        self._tap_for_scene(
            observation, BuilderScene.RESULT, observation.return_center, token, "return home"
        )

    def deploy(self, token: CancellationToken, *, stage: Literal[1, 2]) -> None:
        if stage not in (1, 2):
            raise SafetyStop("Builder Base deployment stage must be 1 or 2")
        token.checkpoint()
        observation, frame = self._observe_frame()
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
        remaining = timeout_s
        while True:
            observation = self.observe(token)
            if observation.scene is expected and self.scene_is_confirmed(observation):
                return observation
            if remaining <= 0.0:
                raise SafetyStop(f"Timed out waiting for {expected.value}")
            delay = min(interval_s, remaining)
            token.wait(delay)
            remaining -= delay

    def monitor_battle(
        self, token: CancellationToken, *, stage: Literal[1, 2]
    ) -> BattleOutcome:
        from autococ.builder_base.engine import BattleOutcome

        if stage not in (1, 2):
            raise SafetyStop("Builder Base battle stage must be 1 or 2")
        remaining = BATTLE_TIMEOUT_S
        until_ability_s = self._ability_first_delay_s
        ability_attempts = 0
        while True:
            observation = self.observe(token)
            if observation.scene is BuilderScene.RESULT and self.scene_is_confirmed(observation):
                return BattleOutcome.RESULT
            if stage == 1 and self._two_stage_enabled and self._is_second_stage_ready(observation):
                return BattleOutcome.SECOND_STAGE
            if remaining <= 0.0:
                raise SafetyStop("Timed out waiting for Builder Base battle progress")

            delay = min(POLL_INTERVAL_S, remaining, until_ability_s)
            token.wait(delay)
            remaining -= delay
            until_ability_s -= delay
            if until_ability_s > 0.0:
                continue
            ability_attempts += 1
            current = self.observe(token)
            if current.scene is BuilderScene.RESULT and self.scene_is_confirmed(current):
                return BattleOutcome.RESULT
            if stage == 1 and self._two_stage_enabled and self._is_second_stage_ready(current):
                return BattleOutcome.SECOND_STAGE
            if self._can_attempt_ability(current, stage=stage):
                if current.ability_center is None:
                    self._skipped_ability_attempts += 1
                else:
                    self.use_ability(current, token)
            if ability_attempts >= self._ability_max_uses:
                until_ability_s = float("inf")
            else:
                until_ability_s = self._ability_interval_s

    def _tap_for_scene(
        self,
        observation: BuilderObservation,
        expected: BuilderScene,
        center: Point | None,
        token: CancellationToken,
        role: str,
    ) -> None:
        self._require_scene(observation, expected)
        self._tap_center(observation, center, token, role)

    def _tap_center(
        self,
        observation: BuilderObservation,
        center: Point | None,
        token: CancellationToken,
        role: str,
    ) -> None:
        if center is None or not self._in_viewport(center, observation):
            raise SafetyStop(f"No safe matched center for {role}")
        token.checkpoint()
        self._session.tap(token, center.x, center.y)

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
            raise SafetyStop("Screenshot must be a decodable non-empty PNG") from error
        return self._vision.observe(frame), frame

    @staticmethod
    def _in_viewport(point: Point, observation: BuilderObservation) -> bool:
        return (
            0 <= point.x < observation.viewport.width
            and 0 <= point.y < observation.viewport.height
        )

    @staticmethod
    def _is_second_stage_ready(observation: BuilderObservation) -> bool:
        return (
            observation.scene is BuilderScene.STAGE2_BATTLE
            and observation.confidence >= MIN_SCENE_CONFIDENCE
            and observation.damage_percent is not None
            and observation.damage_percent >= 100
            and observation.damage_confidence >= MIN_DAMAGE_CONFIDENCE
        )

    def _can_attempt_ability(
        self, observation: BuilderObservation, *, stage: Literal[1, 2]
    ) -> bool:
        expected = BuilderScene.BATTLE if stage == 1 else BuilderScene.STAGE2_BATTLE
        return self.scene_is_confirmed(observation) and observation.scene is expected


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
]
