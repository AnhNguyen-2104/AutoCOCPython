"""Bounded, fail-closed Main Village farming state machine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeVar, cast

from autococ.config.models import MainVillageSettings
from autococ.controller import CancellationToken
from autococ.events import BotEvent, BotState, EventBus
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    ResultResources,
    SessionLoot,
)
from autococ.main_village.policy import meets_resource_thresholds
from autococ.main_village.port import (
    ARMY_RECHECK_S,
    ARMY_WAIT_TIMEOUT_S,
    BATTLE_RESULT_TIMEOUT_S,
    MAX_OPPONENT_SKIPS,
    NAVIGATION_TIMEOUT_S,
    OPPONENT_TIMEOUT_S,
    MainVillageDevicePort,
    SafetyStop,
)


class MainVillagePort(Protocol):
    def scene_is_confirmed(self, observation: MainObservation) -> bool: ...

    def wait_for_scene(
        self,
        token: CancellationToken,
        expected: MainScene,
        *,
        timeout_s: float,
    ) -> MainObservation: ...

    def wait_for_scene_departure(
        self,
        token: CancellationToken,
        scene: MainScene,
        *,
        timeout_s: float,
    ) -> MainObservation: ...

    def wait_for_any_scene(
        self,
        token: CancellationToken,
        expected: frozenset[MainScene],
        *,
        timeout_s: float,
    ) -> MainObservation: ...

    def observe(self, token: CancellationToken) -> MainObservation: ...

    def open_attack(self, token: CancellationToken) -> None: ...

    def find_match(self, token: CancellationToken) -> bool: ...

    def confirm_army_attack(self, token: CancellationToken) -> None: ...

    def skip_opponent(self, token: CancellationToken) -> None: ...

    def deploy(self, token: CancellationToken) -> None: ...

    def read_result_resources(self, token: CancellationToken) -> ResultResources: ...

    def return_home(self, token: CancellationToken) -> None: ...


T = TypeVar("T")
OPPONENT_RESOURCE_RETRY_INTERVAL_S = 0.5


class MainVillageEngine:
    """Farm one or more confirmed Main Village battles without fallback input."""

    def __init__(
        self,
        port: MainVillageDevicePort,
        settings: MainVillageSettings,
        events: EventBus,
        *,
        continuous: bool = False,
        max_battles: int | None = None,
        max_opponent_skips: int = MAX_OPPONENT_SKIPS,
        army_recheck_s: float = ARMY_RECHECK_S,
        army_wait_timeout_s: float = ARMY_WAIT_TIMEOUT_S,
    ) -> None:
        if max_battles is not None and max_battles < 1:
            raise ValueError("max_battles must be positive when provided")
        if max_opponent_skips < 1:
            raise ValueError("max_opponent_skips must be positive")
        if army_recheck_s <= 0.0 or army_wait_timeout_s <= 0.0:
            raise ValueError("Army wait values must be positive")
        self._port = cast(MainVillagePort, port)
        self._settings = settings
        self._events = events
        self._continuous = continuous
        self._max_battles = max_battles
        self._max_opponent_skips = max_opponent_skips
        self._army_recheck_s = army_recheck_s
        self._army_wait_timeout_s = army_wait_timeout_s

    def run(self, token: CancellationToken) -> None:
        """Run only confirmed transitions, ending after a returned home scene."""
        returned_home: MainObservation | None = None
        army_wait_remaining = self._army_wait_timeout_s
        battles = 0
        session_loot = SessionLoot()
        self._publish("run_started", one_battle=self._max_battles == 1)

        while True:
            home = returned_home or self._wait_for(token, MainScene.HOME, NAVIGATION_TIMEOUT_S)
            self._require_scene(home, MainScene.HOME)
            self._publish("home_verified")

            self._transition(token, self._port.open_attack)
            match_menu = self._wait_for(token, MainScene.MATCH_MENU, NAVIGATION_TIMEOUT_S)
            self._require_scene(match_menu, MainScene.MATCH_MENU)
            if not self._transition(token, self._port.find_match):
                self._publish("waiting_army")
                if army_wait_remaining <= 0.0:
                    raise SafetyStop("army wait timeout reached")
                delay = min(self._army_recheck_s, army_wait_remaining)
                token.wait(delay)
                army_wait_remaining -= delay
                if army_wait_remaining <= 0.0:
                    raise SafetyStop("army wait timeout reached")
                returned_home = None
                continue

            army_wait_remaining = self._army_wait_timeout_s
            self._publish("matchmaking")
            first_matchmaking_scene = self._wait_for_any(
                token,
                frozenset({MainScene.ARMY_REVIEW, MainScene.OPPONENT}),
                OPPONENT_TIMEOUT_S,
            )
            if first_matchmaking_scene.scene is MainScene.ARMY_REVIEW:
                self._require_scene(first_matchmaking_scene, MainScene.ARMY_REVIEW)
                self._publish("army_review_confirmed")
                self._transition(token, self._port.confirm_army_attack)
                self._publish("matchmaking")
                self._run_opponent_search(token)
            else:
                self._run_opponent_search(token, initial=first_matchmaking_scene)
            self._publish(
                "deployment_started",
                combo=self._settings.combo_name,
                direction=self._settings.deployment_direction.value,
            )
            self._transition(token, self._port.deploy)
            self._publish("battle_wait")
            result = self._wait_for(token, MainScene.RESULT, BATTLE_RESULT_TIMEOUT_S)
            self._require_scene(result, MainScene.RESULT)
            result_resources = self._transition(token, self._port.read_result_resources)
            if result_resources.is_readable:
                session_loot = session_loot.add(result_resources)
                self._publish(
                    "session_loot_updated",
                    gold=session_loot.gold,
                    elixir=session_loot.elixir,
                    dark_elixir=session_loot.dark_elixir,
                    completed_battles=session_loot.completed_battles,
                )
            else:
                self._publish("result_loot_unreadable")
            self._transition(token, self._port.return_home)
            returned_home = self._wait_for(token, MainScene.HOME, NAVIGATION_TIMEOUT_S)
            self._require_scene(returned_home, MainScene.HOME)
            self._publish("returned_home")
            battles += 1

            if self._max_battles is not None and battles >= self._max_battles:
                return
            if not self._continuous and self._max_battles is None:
                return

    def _run_opponent_search(
        self,
        token: CancellationToken,
        initial: MainObservation | None = None,
    ) -> None:
        skips = 0
        opponent = initial
        while True:
            if opponent is None:
                opponent = self._wait_for(token, MainScene.OPPONENT, OPPONENT_TIMEOUT_S)
            self._require_scene(opponent, MainScene.OPPONENT)
            if (
                opponent.resources.gold is None
                or opponent.resources.elixir is None
                or opponent.resources.dark_elixir is None
            ):
                self._publish("opponent_resource_retry")
                token.wait(OPPONENT_RESOURCE_RETRY_INTERVAL_S)
                opponent = self._port.observe(token)
                self._require_scene(opponent, MainScene.OPPONENT)
            details = self._resource_details(opponent)
            if meets_resource_thresholds(opponent.resources, self._settings):
                self._publish("opponent_accepted", **details)
                return
            self._transition(token, self._port.skip_opponent)
            self._wait_for_scene_departure(
                token,
                MainScene.OPPONENT,
                OPPONENT_TIMEOUT_S,
            )
            skips += 1
            self._publish("opponent_skipped", **details, skips=skips)
            if skips >= self._max_opponent_skips:
                raise SafetyStop("Opponent skip limit reached")
            opponent = None

    def _wait_for(
        self,
        token: CancellationToken,
        scene: MainScene,
        timeout_s: float,
    ) -> MainObservation:
        token.checkpoint()
        return self._port.wait_for_scene(token, scene, timeout_s=timeout_s)

    def _wait_for_any(
        self,
        token: CancellationToken,
        scenes: frozenset[MainScene],
        timeout_s: float,
    ) -> MainObservation:
        token.checkpoint()
        return self._port.wait_for_any_scene(token, scenes, timeout_s=timeout_s)

    def _wait_for_scene_departure(
        self,
        token: CancellationToken,
        scene: MainScene,
        timeout_s: float,
    ) -> MainObservation:
        token.checkpoint()
        return self._port.wait_for_scene_departure(token, scene, timeout_s=timeout_s)

    @staticmethod
    def _transition(
        token: CancellationToken,
        action: Callable[[CancellationToken], T],
    ) -> T:
        token.checkpoint()
        return action(token)

    def _require_scene(self, observation: MainObservation, expected: MainScene) -> None:
        if observation.scene is not expected or not self._port.scene_is_confirmed(
            observation
        ):
            raise SafetyStop(f"Expected confirmed {expected.value} scene")

    def _resource_details(self, observation: MainObservation) -> dict[str, object]:
        resources = observation.resources
        return {
            "gold": resources.gold,
            "elixir": resources.elixir,
            "dark_elixir": resources.dark_elixir,
            "resource_confidence": resources.confidence,
            "min_gold": self._settings.min_gold,
            "min_elixir": self._settings.min_elixir,
            "min_dark_elixir": self._settings.min_dark_elixir,
            "min_gold_elixir_sum": self._settings.min_gold_elixir_sum,
        }

    def _publish(self, phase: str, **details: object) -> None:
        self._events.publish(
            BotEvent(
                state=BotState.RUNNING,
                message=f"Main Village {phase}",
                details={"phase": phase, **details},
            )
        )


__all__ = ["MainVillageEngine", "SafetyStop"]
