"""Bounded orchestration for confirmed Builder Base attacks."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Literal, Protocol, TypeVar, cast

from autococ.builder_base.models import BuilderObservation, BuilderScene
from autococ.builder_base.port import (
    HOME_TIMEOUT_S,
    MATCH_MENU_TIMEOUT_S,
    OPPONENT_TIMEOUT_S,
    RESULT_TIMEOUT_S,
    BuilderBaseDevicePort,
    SafetyStop,
)
from autococ.config.models import BuilderBaseSettings
from autococ.controller import CancellationToken
from autococ.events import BotEvent, BotState, EventBus


class BattleOutcome(StrEnum):
    SECOND_STAGE = "second_stage"
    RESULT = "result"


class BuilderBasePort(Protocol):
    def observe(self, token: CancellationToken) -> BuilderObservation: ...

    def scene_is_confirmed(self, observation: BuilderObservation) -> bool: ...

    def open_attack(self, observation: BuilderObservation, token: CancellationToken) -> None: ...

    def find_match(self, observation: BuilderObservation, token: CancellationToken) -> None: ...

    def deploy(self, token: CancellationToken, *, stage: Literal[1, 2]) -> None: ...

    def monitor_battle(
        self, token: CancellationToken, *, stage: Literal[1, 2]
    ) -> BattleOutcome: ...

    def return_home(self, observation: BuilderObservation, token: CancellationToken) -> None: ...

    def wait_for_scene(
        self, token: CancellationToken, expected: BuilderScene, *, timeout_s: float
    ) -> BuilderObservation: ...


T = TypeVar("T")


class BuilderBaseEngine:
    """Run one or more two-stage Builder Base battles without blind recovery."""

    def __init__(
        self,
        port: BuilderBaseDevicePort,
        settings: BuilderBaseSettings,
        events: EventBus,
        *,
        max_battles: int = 1,
        continuous_test_limit: int | None = None,
    ) -> None:
        if max_battles < 0:
            raise ValueError("max_battles must be zero or positive")
        if continuous_test_limit is not None and continuous_test_limit < 1:
            raise ValueError("continuous_test_limit must be positive when provided")
        self._port = cast(BuilderBasePort, port)
        self._settings = settings
        self._events = events
        self._max_battles = max_battles
        self._continuous_test_limit = continuous_test_limit

    def run(self, token: CancellationToken) -> None:
        """Complete only confirmed battles; count them only after returned Builder Home."""
        completed = 0
        returned_home: BuilderObservation | None = None
        try:
            while self._should_continue(completed):
                home = returned_home or self._observe_home(token)
                self._transition(token, self._port.open_attack, home)
                match_menu = self._wait_for(token, BuilderScene.MATCH_MENU, MATCH_MENU_TIMEOUT_S)
                self._transition(token, self._port.find_match, match_menu)
                self._wait_for(token, BuilderScene.STAGE1_PREP, OPPONENT_TIMEOUT_S)
                self._transition(token, self._port.deploy, stage=1)
                outcome = self._transition(token, self._port.monitor_battle, stage=1)
                if self._settings.two_stage_enabled and outcome is BattleOutcome.SECOND_STAGE:
                    self._transition(token, self._port.deploy, stage=2)
                    outcome = self._transition(token, self._port.monitor_battle, stage=2)
                if outcome is not BattleOutcome.RESULT:
                    raise SafetyStop("Builder Base battle did not reach a confirmed result")
                result = self._wait_for(token, BuilderScene.RESULT, RESULT_TIMEOUT_S)
                self._transition(token, self._port.return_home, result)
                returned_home = self._wait_for(token, BuilderScene.HOME, HOME_TIMEOUT_S)
                token.checkpoint()
                completed += 1
                self._publish("returned_home", completed=completed)
        except SafetyStop as error:
            self._publish("safety_stop", reason=str(error))
            raise

    def _observe_home(self, token: CancellationToken) -> BuilderObservation:
        token.checkpoint()
        home = self._port.observe(token)
        self._require_scene(home, BuilderScene.HOME)
        self._publish("home_verified")
        return home

    def _wait_for(
        self, token: CancellationToken, expected: BuilderScene, timeout_s: float
    ) -> BuilderObservation:
        token.checkpoint()
        observation = self._port.wait_for_scene(token, expected, timeout_s=timeout_s)
        self._require_scene(observation, expected)
        return observation

    def _require_scene(self, observation: BuilderObservation, expected: BuilderScene) -> None:
        if observation.scene is not expected or not self._port.scene_is_confirmed(observation):
            raise SafetyStop(f"Expected confirmed {expected.value} scene")

    def _should_continue(self, completed: int) -> bool:
        if self._max_battles > 0:
            return completed < self._max_battles
        return self._continuous_test_limit is None or completed < self._continuous_test_limit

    @staticmethod
    def _transition(
        token: CancellationToken,
        action: Callable[..., T],
        *args: object,
        **kwargs: object,
    ) -> T:
        token.checkpoint()
        return action(*args, token, **kwargs)

    def _publish(self, phase: str, **details: int | str) -> None:
        self._events.publish(
            BotEvent(
                state=BotState.RUNNING,
                message=f"Builder Base {phase}",
                details={"phase": phase, **details},
            )
        )


__all__ = ["BattleOutcome", "BuilderBaseEngine", "BuilderBasePort", "SafetyStop"]
