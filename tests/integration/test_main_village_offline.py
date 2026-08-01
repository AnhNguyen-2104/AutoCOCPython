"""Offline Main Village flow coverage with no connected emulator required."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.adb.gestures import GestureObserver
from autococ.config.models import AppConfig, MainVillageSettings
from autococ.controller import CancellationToken
from autococ.deployment.executor import DeploymentExecutor
from autococ.deployment.models import DeploymentProgram, Direction
from autococ.domain import BotMode
from autococ.events import EventBus
from autococ.main_village.engine import MainVillageEngine
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    ResultResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.port import MAIN_VILLAGE_GEM_EXCLUSIONS, MainVillageDevicePort
from autococ.runtime import AutomationRuntime
from autococ.vision.geometry import Point, Rect


@dataclass
class FakeToken:
    waits: list[float] = field(default_factory=list)

    def checkpoint(self) -> None:
        return

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)


@dataclass
class ReplaySession:
    frames: deque[bytes]
    serial: str = "127.0.0.1:16384"
    actions: list[tuple[object, ...]] = field(default_factory=list)

    def capture_png(self) -> bytes:
        return self.frames.popleft()

    def tap(self, token: FakeToken, x: int, y: int) -> None:
        token.checkpoint()
        self.actions.append(("tap", x, y))

    def press_back(self, token: FakeToken) -> None:
        token.checkpoint()
        self.actions.append(("back",))

    def pinch_in(
        self,
        token: FakeToken,
        *,
        percent: int = 80,
        steps: int = 10,
        observer: GestureObserver | None = None,
    ) -> None:
        del observer
        token.checkpoint()
        self.actions.append(("pinch", percent, steps))

    def swipe(
        self,
        token: FakeToken,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None:
        token.checkpoint()
        self.actions.append(("swipe", start_x, start_y, end_x, end_y, duration_ms))


@dataclass
class ReplayVision:
    observations: deque[MainObservation]
    result_resources: ResultResources = field(
        default_factory=lambda: ResultResources(0, 0, 0, confidence=1.0)
    )

    def observe(self, _png: bytes) -> MainObservation:
        return self.observations.popleft()

    def read_result_resources(self, _png: bytes) -> ResultResources:
        return self.result_resources


class FakeAssets:
    def __init__(self, icon: NDArray[np.uint8]) -> None:
        self._icon = icon

    def deployment_template(self, filename: str) -> NDArray[np.uint8]:
        assert filename == "dragon.png"
        return self._icon

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {}


class FakeCatalog:
    def __init__(self, program: DeploymentProgram) -> None:
        self._program = program

    def load_builtin(self, name: str, direction: Direction) -> DeploymentProgram:
        assert (name, direction) == ("offline", Direction.TOP_LEFT)
        return self._program


def png(frame: NDArray[np.uint8]) -> bytes:
    encoded, payload = cv2.imencode(".png", frame)
    assert encoded
    return payload.tobytes()


def battle_frame() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    icon = np.array(
        [
            [[0, 0, 0], [255, 255, 255], [0, 0, 0]],
            [[255, 255, 255], [255, 0, 255], [255, 255, 255]],
            [[0, 0, 0], [255, 255, 255], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )
    frame[400:403, 100:103] = icon
    return frame, icon


def observation(
    scene: MainScene,
    *,
    centers: dict[str, Point] | None = None,
    gold: int | None = None,
    elixir: int | None = None,
    dark_elixir: int | None = None,
    find_match_available: bool = False,
) -> MainObservation:
    return MainObservation(
        scene_observation=SceneObservation(scene, 0.95),
        resources=OpponentResources(gold, elixir, dark_elixir, 0.95),
        viewport=Viewport(800, 450),
        action_centers=centers or {},
        find_match_available=find_match_available,
    )


def test_offline_runtime_replays_skip_accept_deploy_battle_and_return_home() -> None:
    battle, icon = battle_frame()
    blank = np.zeros_like(battle)
    session = ReplaySession(
        deque(
            png(frame)
            for frame in (
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                battle,
                blank,
                blank,
                blank,
                blank,
            )
        )
    )
    vision = ReplayVision(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.HOME, centers={"home_attack": Point(30, 40)}),
                observation(MainScene.MATCH_MENU),
                observation(
                    MainScene.MATCH_MENU,
                    centers={"match_find": Point(300, 400)},
                    find_match_available=True,
                ),
                observation(
                    MainScene.OPPONENT,
                    gold=499_999,
                    elixir=500_000,
                    dark_elixir=100,
                ),
                observation(MainScene.OPPONENT, centers={"opponent_next": Point(700, 400)}),
                observation(MainScene.BATTLE),
                observation(
                    MainScene.OPPONENT,
                    gold=500_000,
                    elixir=500_000,
                    dark_elixir=100,
                ),
                observation(MainScene.OPPONENT),
                observation(MainScene.BATTLE),
                observation(MainScene.RESULT),
                observation(MainScene.RESULT),
                observation(MainScene.RESULT, centers={"result_return": Point(750, 100)}),
                observation(MainScene.HOME),
            ]
        )
    )
    program = DeploymentProgram.model_validate(
        {
            "name": "offline",
            "coordinate_sets": {"@troops": [[800, 450], [1000, 600]]},
            "actions": [
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": -1,
                    "coords": "@troops",
                }
            ],
        }
    )
    settings = MainVillageSettings(combo_name="offline")
    events = EventBus()
    port = MainVillageDevicePort(
        cast(object, session),
        cast(object, vision),
        cast(object, FakeCatalog(program)),
        DeploymentExecutor(
            session,
            FakeAssets(icon),
            gem_exclusions=MAIN_VILLAGE_GEM_EXCLUSIONS,
        ),
        settings,
        Direction.TOP_LEFT,
        events,
    )
    runtime = AutomationRuntime(
        cast(object, session),
        AppConfig(main_village=settings),
        events,
        main_village_factory=lambda _session, configured, bus: MainVillageEngine(
            port, configured, bus, max_battles=1
        ),
    )
    token = FakeToken()

    runtime.worker(BotMode.MAIN_VILLAGE, cast(CancellationToken, token))

    assert session.actions == [
        ("tap", 30, 40),
        ("tap", 300, 400),
        ("tap", 700, 400),
        ("pinch", 80, 10),
        ("pinch", 80, 10),
        ("tap", 101, 401),
        ("tap", 400, 225),
        ("tap", 500, 300),
        ("tap", 750, 100),
    ]
    assert token.waits == [0.35, 1.0, 0.08, 0.08]
    gem = Rect(750, 0, 800, 50)
    assert all(
        not (gem.left <= action[1] < gem.right and gem.top <= action[2] < gem.bottom)
        for action in session.actions
        if action[0] == "tap"
    )


def test_offline_runtime_confirms_army_before_replaying_main_village_battle() -> None:
    battle, icon = battle_frame()
    blank = np.zeros_like(battle)
    session = ReplaySession(
        deque(
            png(frame)
            for frame in (
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                blank,
                battle,
                blank,
                blank,
                blank,
                blank,
            )
        )
    )
    vision = ReplayVision(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.HOME, centers={"home_attack": Point(30, 40)}),
                observation(MainScene.MATCH_MENU),
                observation(
                    MainScene.MATCH_MENU,
                    centers={"match_find": Point(300, 400)},
                    find_match_available=True,
                ),
                observation(MainScene.ARMY_REVIEW),
                observation(
                    MainScene.ARMY_REVIEW,
                    centers={"army_attack": Point(350, 410)},
                ),
                observation(
                    MainScene.OPPONENT,
                    gold=500_000,
                    elixir=500_000,
                    dark_elixir=100,
                ),
                observation(MainScene.BATTLE),
                observation(MainScene.BATTLE),
                observation(MainScene.RESULT),
                observation(MainScene.RESULT),
                observation(MainScene.RESULT, centers={"result_return": Point(750, 100)}),
                observation(MainScene.HOME),
            ]
        )
    )
    program = DeploymentProgram.model_validate(
        {
            "name": "offline",
            "coordinate_sets": {"@troops": [[800, 450], [1000, 600]]},
            "actions": [
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": -1,
                    "coords": "@troops",
                }
            ],
        }
    )
    settings = MainVillageSettings(combo_name="offline")
    events = EventBus()
    port = MainVillageDevicePort(
        cast(object, session),
        cast(object, vision),
        cast(object, FakeCatalog(program)),
        DeploymentExecutor(
            session,
            FakeAssets(icon),
            gem_exclusions=MAIN_VILLAGE_GEM_EXCLUSIONS,
        ),
        settings,
        Direction.TOP_LEFT,
        events,
    )
    runtime = AutomationRuntime(
        cast(object, session),
        AppConfig(main_village=settings),
        events,
        main_village_factory=lambda _session, configured, bus: MainVillageEngine(
            port, configured, bus, max_battles=1
        ),
    )

    runtime.worker(BotMode.MAIN_VILLAGE, cast(CancellationToken, FakeToken()))

    assert session.actions == [
        ("tap", 30, 40),
        ("tap", 300, 400),
        ("tap", 350, 410),
        ("pinch", 80, 10),
        ("pinch", 80, 10),
        ("tap", 101, 401),
        ("tap", 400, 225),
        ("tap", 500, 300),
        ("tap", 750, 100),
    ]
