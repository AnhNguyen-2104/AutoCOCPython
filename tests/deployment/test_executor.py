from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from autococ.deployment.executor import DeploymentExecutor, DeploymentSafetyError
from autococ.deployment.models import DeploymentProgram
from autococ.vision.geometry import Rect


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
class FakeSession:
    taps: list[tuple[int, int]] = field(default_factory=list)
    swipes: list[tuple[int, int, int, int, int]] = field(default_factory=list)

    def tap(self, token: FakeToken, x: int, y: int) -> None:
        token.checkpoint()
        self.taps.append((x, y))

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
        self.swipes.append((start_x, start_y, end_x, end_y, duration_ms))


class FakeAssets:
    def __init__(self, templates: dict[str, NDArray[np.uint8]]) -> None:
        self._templates = templates

    def deployment_template(self, filename: str) -> NDArray[np.uint8]:
        return self._templates[filename]

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {}

    def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {}


def icon_frame() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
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


def troop_program(*, points: list[list[int]] | None = None) -> DeploymentProgram:
    return DeploymentProgram.model_validate(
        {
            "name": "test",
            "coordinate_sets": {"@troops": points or [[800, 450], [1000, 600]]},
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


def test_selects_bottom_bar_icon_before_scaled_deployment_points() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    executor = DeploymentExecutor(session, FakeAssets({"dragon.png": icon}))

    executor.execute(troop_program(), frame, FakeToken())

    assert session.taps == [(101, 401), (400, 225), (500, 300)]
    assert all(0 <= x < 800 and 0 <= y < 450 for x, y in session.taps)


def test_executor_waits_120_ms_between_consecutive_deployment_inputs() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    token = FakeToken()

    DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
        troop_program(), frame, token
    )

    assert token.waits == [0.12] * (len(session.taps) - 1)


def test_executor_reports_each_category_once_in_execution_order() -> None:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    rng = np.random.default_rng(1234)
    templates = {
        name: rng.integers(0, 256, size=(5, 5, 3), dtype=np.uint8)
        for name in ("balloon.png", "dragon.png", "siege.png", "queen.png", "rage.png")
    }
    for index, template in enumerate(templates.values()):
        left = 100 + index * 50
        frame[400:405, left : left + 5] = template

    class CategoryAssets(FakeAssets):
        def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"queen.png": templates["queen.png"]}

        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"siege.png": templates["siege.png"]}

    program = DeploymentProgram.model_validate(
        {
            "name": "categories",
            "actions": [
                {
                    "type": "drop_troop",
                    "troop_name": "balloon.png",
                    "count": 1,
                    "coords": "@custom",
                    "custom_points": [[600, 300]],
                },
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": 1,
                    "coords": "@custom",
                    "custom_points": [[650, 350]],
                },
                {"type": "delay", "time_ms": 10},
                {
                    "type": "drop_siege",
                    "siege_name": "all",
                    "coords": "@custom",
                    "custom_points": [[700, 400]],
                },
                {
                    "type": "drop_hero",
                    "hero_name": "all",
                    "coords": "@custom",
                    "custom_points": [[750, 450]],
                },
                {
                    "type": "drop_spell",
                    "spell_name": "rage.png",
                    "coords": "@custom",
                    "custom_points": [[800, 500]],
                },
            ],
        }
    )
    categories: list[str] = []

    DeploymentExecutor(
        FakeSession(),
        CategoryAssets(
            {
                "balloon.png": templates["balloon.png"],
                "dragon.png": templates["dragon.png"],
                "rage.png": templates["rage.png"],
            }
        ),
    ).execute(program, frame, FakeToken(), action_observer=categories.append)

    assert categories == ["troops", "siege", "heroes", "spells"]


def test_missing_or_low_confidence_icon_fails_before_any_deployment_click() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    executor = DeploymentExecutor(session, FakeAssets({"dragon.png": icon}))

    with pytest.raises(DeploymentSafetyError, match="icon"):
        executor.execute(troop_program(), np.zeros_like(frame), FakeToken())

    assert session.taps == []


def test_unreadable_icon_fails_closed_before_any_deployment_click() -> None:
    frame, _ = icon_frame()
    session = FakeSession()

    class UnreadableAssets:
        def deployment_template(self, filename: str) -> NDArray[np.uint8]:
            raise OSError(f"cannot read {filename}")

    with pytest.raises(DeploymentSafetyError, match="Missing deployment icon"):
        DeploymentExecutor(session, UnreadableAssets()).execute(
            troop_program(), frame, FakeToken()
        )

    assert session.taps == []


def test_delay_uses_cancellation_aware_wait_and_cancellation_stops_later_actions() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    program = DeploymentProgram.model_validate(
        {
            "name": "delayed",
            "coordinate_sets": {"@troops": [[800, 450]]},
            "actions": [
                {"type": "delay", "time_ms": 250},
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": 1,
                    "coords": "@troops",
                },
            ],
        }
    )
    token = FakeToken(cancel_after_wait=True)

    with pytest.raises(RuntimeError, match="cancelled"):
        DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(program, frame, token)

    assert token.waits == [0.25]
    assert session.taps == []


def test_rejects_configured_gem_button_exclusion_before_clicking() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    executor = DeploymentExecutor(
        session,
        FakeAssets({"dragon.png": icon}),
        gem_exclusions=(Rect(790, 440, 810, 460),),
    )

    with pytest.raises(DeploymentSafetyError, match="gem"):
        executor.execute(troop_program(points=[[800, 450]]), frame, FakeToken())

    assert session.taps == []


def test_rejects_an_icon_selection_inside_a_configured_gem_exclusion() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    executor = DeploymentExecutor(
        session,
        FakeAssets({"dragon.png": icon}),
        gem_exclusions=(Rect(190, 790, 210, 820),),
    )

    with pytest.raises(DeploymentSafetyError, match="gem"):
        executor.execute(troop_program(), frame, FakeToken())

    assert session.taps == []


def test_ambiguous_duplicate_icon_fails_closed_before_any_tap() -> None:
    frame, icon = icon_frame()
    frame[400:403, 200:203] = icon
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="ambiguous"):
        DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
            troop_program(), frame, FakeToken()
        )

    assert session.taps == []


def test_named_hero_must_be_an_allowlisted_detected_hero_slot() -> None:
    frame, icon = icon_frame()
    program = DeploymentProgram.model_validate(
        {
            "name": "bad-hero",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [{"type": "drop_hero", "hero_name": "dragon.png", "coords": "@heroes"}],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="hero"):
        DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
            program, frame, FakeToken()
        )

    assert session.taps == []


class SwipeSession(FakeSession):
    def __init__(self, recaptured: NDArray[np.uint8]) -> None:
        super().__init__()
        self._recaptured = recaptured

    def capture_png(self) -> bytes:
        encoded, payload = cv2.imencode(".png", self._recaptured)
        assert encoded
        return payload.tobytes()


def test_discovers_icon_after_one_bounded_swipe_and_recapture() -> None:
    recaptured, icon = icon_frame()
    session = SwipeSession(recaptured)

    DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
        troop_program(points=[[800, 450]]), np.zeros_like(recaptured), FakeToken()
    )

    assert len(session.swipes) == 1
    assert session.taps == [(101, 401), (400, 225)]


def test_all_heroes_selects_and_deploys_each_detected_slot_in_order() -> None:
    frame, queen = icon_frame()
    king = queen.copy()
    king[1, 1] = [0, 255, 0]
    frame[400:403, 200:203] = king

    class HeroAssets(FakeAssets):
        def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"queen.png": queen, "king.png": king}

    program = DeploymentProgram.model_validate(
        {
            "name": "heroes",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [{"type": "drop_hero", "hero_name": "all", "coords": "@heroes"}],
        }
    )
    session = FakeSession()

    DeploymentExecutor(session, HeroAssets({})).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (400, 225), (201, 401), (400, 225)]


def test_missing_all_hero_slots_skips_only_hero_action_and_deploys_troops() -> None:
    frame, troop_icon = icon_frame()
    unavailable_hero = np.full((3, 3, 3), 127, dtype=np.uint8)

    class UnavailableHeroAssets(FakeAssets):
        def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"queen.png": unavailable_hero}

    program = DeploymentProgram.model_validate(
        {
            "name": "optional-all-heroes",
            "coordinate_sets": {
                "@heroes": [[800, 450]],
                "@troops": [[1000, 600]],
            },
            "actions": [
                {"type": "drop_hero", "hero_name": "all", "coords": "@heroes"},
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": -1,
                    "coords": "@troops",
                },
            ],
        }
    )
    session = FakeSession()

    DeploymentExecutor(
        session,
        UnavailableHeroAssets({"dragon.png": troop_icon}),
    ).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (500, 300)]


def test_all_siege_selects_detected_slot_before_deployment_point() -> None:
    frame, siege_icon = icon_frame()

    class SiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"wall-wrecker.png": siege_icon}

    program = DeploymentProgram.model_validate(
        {
            "name": "all-siege",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [{"type": "drop_siege", "siege_name": "all", "coords": "@heroes"}],
        }
    )
    session = FakeSession()

    DeploymentExecutor(session, SiegeAssets({})).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (400, 225)]


def test_missing_all_siege_skips_only_siege_action_and_deploys_troops() -> None:
    frame, troop_icon = icon_frame()
    unavailable_siege = np.full((3, 3, 3), 127, dtype=np.uint8)

    class UnavailableSiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"wall-wrecker.png": unavailable_siege}

    program = DeploymentProgram.model_validate(
        {
            "name": "optional-all-siege",
            "coordinate_sets": {
                "@heroes": [[800, 450]],
                "@troops": [[1000, 600]],
            },
            "actions": [
                {"type": "drop_siege", "siege_name": "all", "coords": "@heroes"},
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": -1,
                    "coords": "@troops",
                },
            ],
        }
    )
    session = FakeSession()

    DeploymentExecutor(
        session,
        UnavailableSiegeAssets({"dragon.png": troop_icon}),
    ).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (500, 300)]


def test_unreadable_all_siege_registry_fails_before_later_troop_taps() -> None:
    frame, troop_icon = icon_frame()

    class UnreadableSiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            raise ValueError("cannot load siege templates")

    program = DeploymentProgram.model_validate(
        {
            "name": "unreadable-all-siege",
            "coordinate_sets": {
                "@heroes": [[800, 450]],
                "@troops": [[1000, 600]],
            },
            "actions": [
                {"type": "drop_siege", "siege_name": "all", "coords": "@heroes"},
                {
                    "type": "drop_troop",
                    "troop_name": "dragon.png",
                    "count": -1,
                    "coords": "@troops",
                },
            ],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="siege"):
        DeploymentExecutor(
            session,
            UnreadableSiegeAssets({"dragon.png": troop_icon}),
        ).execute(program, frame, FakeToken())

    assert session.taps == []


def test_named_siege_must_be_in_siege_allowlist_before_any_tap() -> None:
    frame, icon = icon_frame()
    program = DeploymentProgram.model_validate(
        {
            "name": "unallowlisted-siege",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [
                {
                    "type": "drop_siege",
                    "siege_name": "dragon.png",
                    "coords": "@heroes",
                }
            ],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="siege"):
        DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
            program, frame, FakeToken()
        )

    assert session.taps == []


def test_named_siege_selects_allowlisted_detected_slot_before_deployment_point() -> None:
    frame, siege_icon = icon_frame()

    class SiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"wall-wrecker.png": siege_icon}

    program = DeploymentProgram.model_validate(
        {
            "name": "named-siege",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [
                {
                    "type": "drop_siege",
                    "siege_name": "wall-wrecker.png",
                    "coords": "@heroes",
                }
            ],
        }
    )
    session = FakeSession()

    DeploymentExecutor(session, SiegeAssets({})).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (400, 225)]


def test_all_siege_rejects_multiple_custom_points_before_any_tap() -> None:
    frame, siege_icon = icon_frame()

    class SiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"wall-wrecker.png": siege_icon}

    program = DeploymentProgram.model_validate(
        {
            "name": "all-siege-multiple-points",
            "actions": [
                {
                    "type": "drop_siege",
                    "siege_name": "all",
                    "coords": "@custom",
                    "custom_points": [[800, 450], [1000, 600]],
                }
            ],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="exactly one"):
        DeploymentExecutor(session, SiegeAssets({})).execute(program, frame, FakeToken())

    assert session.taps == []


def test_named_siege_rejects_multiple_custom_points_before_any_tap() -> None:
    frame, siege_icon = icon_frame()

    class SiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {"wall-wrecker.png": siege_icon}

    program = DeploymentProgram.model_validate(
        {
            "name": "named-siege-multiple-points",
            "actions": [
                {
                    "type": "drop_siege",
                    "siege_name": "wall-wrecker.png",
                    "coords": "@custom",
                    "custom_points": [[800, 450], [1000, 600]],
                }
            ],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="exactly one"):
        DeploymentExecutor(session, SiegeAssets({})).execute(program, frame, FakeToken())

    assert session.taps == []


def test_all_siege_deduplicates_templates_detected_at_same_center() -> None:
    frame, siege_icon = icon_frame()

    class DuplicateSiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {
                "wall-wrecker.png": siege_icon,
                "battle-blimp.png": siege_icon.copy(),
            }

    program = DeploymentProgram.model_validate(
        {
            "name": "duplicate-siege-center",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [{"type": "drop_siege", "siege_name": "all", "coords": "@heroes"}],
        }
    )
    session = FakeSession()

    DeploymentExecutor(session, DuplicateSiegeAssets({})).execute(program, frame, FakeToken())

    assert session.taps == [(101, 401), (400, 225)]


def test_all_siege_rejects_multiple_distinct_detected_slots_before_any_tap() -> None:
    frame, wall_wrecker = icon_frame()
    battle_blimp = wall_wrecker.copy()
    battle_blimp[1, 1] = [0, 255, 0]
    frame[400:403, 200:203] = battle_blimp

    class MultipleSiegeAssets(FakeAssets):
        def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
            return {
                "wall-wrecker.png": wall_wrecker,
                "battle-blimp.png": battle_blimp,
            }

    program = DeploymentProgram.model_validate(
        {
            "name": "multiple-siege-slots",
            "coordinate_sets": {"@heroes": [[800, 450]]},
            "actions": [{"type": "drop_siege", "siege_name": "all", "coords": "@heroes"}],
        }
    )
    session = FakeSession()

    with pytest.raises(DeploymentSafetyError, match="siege"):
        DeploymentExecutor(session, MultipleSiegeAssets({})).execute(
            program, frame, FakeToken()
        )

    assert session.taps == []
