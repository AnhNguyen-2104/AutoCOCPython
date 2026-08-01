from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from autococ.deployment.executor import DeploymentExecutor, DeploymentSafetyError
from autococ.deployment.models import DeploymentProgram
from autococ.main_village.vision import ResourceDigitReader
from autococ.vision.geometry import Rect


@dataclass
class FakeToken:
    cancelled: bool = False
    cancel_after_wait: bool = False
    waits: list[float] = field(default_factory=list)
    generation: int = 0
    timeline: list[tuple[str, object]] | None = None

    def checkpoint(self) -> None:
        if self.cancelled:
            raise RuntimeError("cancelled")

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)
        if self.timeline is not None:
            self.timeline.append(("wait", seconds))
        self.cancelled = self.cancel_after_wait

    def checkpoint_generation(self) -> int:
        self.checkpoint()
        return self.generation


@dataclass
class FakeSession:
    taps: list[tuple[int, int]] = field(default_factory=list)
    swipes: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    observed_results: deque[bool] = field(default_factory=deque)
    observed_attempts: list[tuple[int, int, int]] = field(default_factory=list)
    timeline: list[tuple[str, object]] | None = None

    def tap(self, token: FakeToken, x: int, y: int) -> None:
        token.checkpoint()
        self.taps.append((x, y))
        if self.timeline is not None:
            self.timeline.append(("tap", (x, y)))

    def tap_observed(
        self,
        token: FakeToken,
        x: int,
        y: int,
        *,
        observation_generation: int,
    ) -> bool:
        token.checkpoint()
        self.observed_attempts.append((x, y, observation_generation))
        authorized = self.observed_results.popleft() if self.observed_results else True
        if not authorized:
            token.generation += 1
            return False
        self.taps.append((x, y))
        if self.timeline is not None:
            self.timeline.append(("tap", (x, y)))
        return True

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

    def deployment_spell_templates(self) -> dict[str, NDArray[np.uint8]]:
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


def card_template(seed: int, *, colored: bool = True) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    brightness = rng.integers(40, 220, size=(12, 12), dtype=np.uint8)
    if not colored:
        return np.repeat(brightness[:, :, None], 3, axis=2)
    return np.stack(
        (
            brightness,
            np.maximum(brightness // 4, 1),
            255 - brightness // 3,
        ),
        axis=2,
    ).astype(np.uint8)


def battle_bar_frame(
    cards: list[tuple[int, NDArray[np.uint8]]],
) -> NDArray[np.uint8]:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    for left, card in cards:
        frame[390 : 390 + card.shape[0], left : left + card.shape[1]] = card
    return frame


def encode_png(frame: NDArray[np.uint8]) -> bytes:
    encoded, payload = cv2.imencode(".png", frame)
    assert encoded
    return payload.tobytes()


@dataclass
class ScriptedCaptureSession(FakeSession):
    frames: deque[bytes] = field(default_factory=deque)
    capture_count: int = 0
    provider_allow_opponent: list[bool] = field(default_factory=list)

    def capture_png(self) -> bytes:
        self.capture_count += 1
        if self.timeline is not None:
            self.timeline.append(("capture", self.capture_count))
        return self.frames.popleft()

    def battle_frame(
        self,
        token: FakeToken,
        *,
        allow_opponent: bool,
    ) -> tuple[NDArray[np.uint8], int]:
        generation = token.checkpoint_generation()
        payload = self.capture_png()
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise DeploymentSafetyError("Battle frame capture could not be decoded safely")
        self.provider_allow_opponent.append(allow_opponent)
        return np.asarray(decoded, dtype=np.uint8), generation


@dataclass
class ScriptedSpellCountReader:
    readings: deque[tuple[int, list[float]] | None]
    rois: list[Rect] = field(default_factory=list)

    def read_roi(
        self,
        frame: NDArray[np.uint8],
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]] | None:
        del frame, binary_threshold
        self.rois.append(rect)
        return self.readings.popleft()


class RecordingResourceDigitReader(ResourceDigitReader):
    def __init__(self, digit_root: Path) -> None:
        super().__init__(digit_root)
        self.rois: list[Rect] = []
        self.thresholds: list[int | None] = []
        self.readings: list[tuple[int, list[float]] | None] = []

    def read_roi(
        self,
        frame: NDArray[np.uint8],
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]] | None:
        self.rois.append(rect)
        self.thresholds.append(binary_threshold)
        reading = super().read_roi(frame, rect, binary_threshold=binary_threshold)
        self.readings.append(reading)
        return reading


class DynamicAssets(FakeAssets):
    def __init__(
        self,
        *,
        spells: dict[str, NDArray[np.uint8]] | None = None,
        heroes: dict[str, NDArray[np.uint8]] | None = None,
    ) -> None:
        super().__init__({})
        self._spells = spells or {}
        self._heroes = heroes or {}

    def deployment_spell_templates(self) -> dict[str, NDArray[np.uint8]]:
        return self._spells

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
        return self._heroes


def all_spell_program(
    *,
    rage: list[list[int]] | None = None,
    freeze: list[list[int]] | None = None,
) -> DeploymentProgram:
    coordinate_sets: dict[str, list[list[int]]] = {
        "@rage": rage or [[800, 300], [1000, 300]],
    }
    if freeze is not None:
        coordinate_sets["@freeze"] = freeze
    return DeploymentProgram.model_validate(
        {
            "name": "all-spells",
            "coordinate_sets": coordinate_sets,
            "actions": [
                {"type": "drop_spell", "spell_name": "all", "coords": "@rage"}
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


def test_executor_waits_80_ms_between_consecutive_deployment_inputs() -> None:
    frame, icon = icon_frame()
    session = FakeSession()
    token = FakeToken()

    DeploymentExecutor(session, FakeAssets({"dragon.png": icon})).execute(
        troop_program(), frame, token
    )

    assert token.waits == [0.08] * (len(session.taps) - 1)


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


def test_all_spells_rescans_until_only_grey_slots_remain() -> None:
    haste = card_template(10)
    grey_rage = card_template(11, colored=False)
    grey_freeze = card_template(12, colored=False)
    active = battle_bar_frame([(100, haste), (200, grey_rage), (300, grey_freeze)])
    depleted = battle_bar_frame(
        [
            (100, card_template(10, colored=False)),
            (200, grey_rage),
            (300, grey_freeze),
        ]
    )
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, active, depleted, depleted)))
    )
    events: list[tuple[str, Mapping[str, object]]] = []

    DeploymentExecutor(
        session,
        DynamicAssets(
            spells={
                "haste_spell.png": haste,
                "no.png": grey_rage,
                "bang.png": grey_freeze,
            }
        ),
    ).execute(
        all_spell_program(),
        np.zeros_like(active),
        FakeToken(),
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150), (106, 396), (500, 150)]
    assert [event for event in events if event[0] == "spell_detected"] == [
        ("spell_detected", {"spell_name": "haste_spell.png", "drop_number": 1}),
        ("spell_detected", {"spell_name": "haste_spell.png", "drop_number": 2}),
    ]
    assert events[-1] == ("spell_slots_depleted", {"drop_count": 2})


def test_all_spells_selects_once_and_casts_readable_quantity_before_recapture() -> None:
    freeze = card_template(113)
    active = battle_bar_frame([(100, freeze)])
    depleted = battle_bar_frame([])
    timeline: list[tuple[str, object]] = []
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted))),
        timeline=timeline,
    )
    token = FakeToken(timeline=timeline)
    events: list[tuple[str, Mapping[str, object]]] = []

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=ScriptedSpellCountReader(deque([None, (4, [1.0])])),
    ).execute(
        all_spell_program(freeze=[[800, 300], [1000, 300]]),
        np.zeros_like(active),
        token,
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [
        (106, 396),
        (400, 150),
        (500, 150),
        (400, 150),
        (500, 150),
    ]
    assert session.capture_count == 3
    assert len([event for event in events if event[0] == "spell_detected"]) == 4
    assert timeline == [
        ("capture", 1),
        ("tap", (106, 396)),
        ("wait", 0.06),
        ("tap", (400, 150)),
        ("wait", 0.06),
        ("tap", (500, 150)),
        ("wait", 0.06),
        ("tap", (400, 150)),
        ("wait", 0.06),
        ("tap", (500, 150)),
        ("wait", 0.5),
        ("capture", 2),
        ("wait", 0.25),
        ("capture", 3),
    ]


def test_spell_count_tries_two_digits_then_one_digit() -> None:
    freeze = card_template(114)
    active = battle_bar_frame([(100, freeze)])
    reader = ScriptedSpellCountReader(deque([None, (4, [1.0])]))
    executor = DeploymentExecutor(
        FakeSession(),
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=reader,
    )
    detection = executor._active_spell_slots(active, FakeToken())[0]

    assert executor._read_spell_count(active, detection) == 4
    assert reader.rois == [Rect(70, 355, 110, 388), Rect(86, 355, 110, 388)]


def test_spell_count_accepts_a_confident_two_digit_quantity() -> None:
    freeze = card_template(117)
    active = battle_bar_frame([(100, freeze)])
    reader = ScriptedSpellCountReader(deque([(12, [0.85, 0.85])]))
    executor = DeploymentExecutor(
        FakeSession(),
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=reader,
    )
    detection = executor._active_spell_slots(active, FakeToken())[0]

    assert executor._read_spell_count(active, detection) == 12
    assert reader.rois == [Rect(70, 355, 110, 388)]


@pytest.mark.parametrize(
    "scores",
    ([0.84], [], [float("nan")], [float("inf")]),
    ids=("low-score", "empty-scores", "nan-score", "infinite-score"),
)
def test_untrusted_spell_count_scores_use_single_cast_fallback(
    scores: list[float],
) -> None:
    freeze = card_template(116)
    active = battle_bar_frame([(100, freeze)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )
    reader = ScriptedSpellCountReader(
        deque([(4, scores.copy()), (4, scores.copy())])
    )

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=reader,
    ).execute(
        all_spell_program(freeze=[[800, 300]]),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150)]
    assert session.capture_count == 3
    assert reader.rois == [Rect(70, 355, 110, 388)]


def test_fixture_backed_x4_badge_uses_real_reader_geometry_and_threshold() -> None:
    freeze = card_template(118)
    active = np.zeros((900, 1600, 3), dtype=np.uint8)
    active[780:792, 200:212] = freeze
    digit_root = Path(__file__).parents[2] / "assets" / "templates" / "digits"
    glyph = cv2.imread(str(digit_root / "4.png"), cv2.IMREAD_UNCHANGED)
    assert glyph is not None and glyph.shape == (24, 18, 4)
    gray = cv2.cvtColor(glyph[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = np.where((gray > 100) & (glyph[:, :, 3] > 0), 255, 0).astype(np.uint8)
    # The fixture has one detached anti-aliased pixel; join it so the runtime
    # connected-component reader sees the complete fixture silhouette.
    cv2.line(mask, (15, 19), (17, 21), 255, 1)
    active[750:774, 190:208] = mask[:, :, None]
    cv2.line(active, (174, 756), (180, 762), (255, 255, 255), 1)
    cv2.line(active, (180, 756), (174, 762), (255, 255, 255), 1)
    depleted = np.zeros_like(active)
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )
    reader = RecordingResourceDigitReader(digit_root)

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=reader,
    ).execute(
        all_spell_program(freeze=[[800, 300], [1000, 300]]),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert reader.rois[:2] == [
        Rect(170, 745, 210, 778),
        Rect(186, 745, 210, 778),
    ]
    assert reader.thresholds[:2] == [100, 100]
    assert all(
        reading is not None
        and reading[0] == 4
        and all(score >= 0.85 for score in reading[1])
        for reading in reader.readings[:2]
    )
    assert session.taps == [
        (206, 786),
        (800, 300),
        (1000, 300),
        (800, 300),
        (1000, 300),
    ]


def test_all_spells_unreadable_quantity_falls_back_to_one_cast_and_rescan() -> None:
    freeze = card_template(115)
    active = battle_bar_frame([(100, freeze)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=ScriptedSpellCountReader(deque([None, None])),
    ).execute(
        all_spell_program(freeze=[[800, 300]]),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150)]
    assert session.capture_count == 3


@pytest.mark.parametrize(
    ("dispatch_results", "expected_taps", "expected_attempts"),
    [
        (deque([False]), [], [(106, 396, 0)]),
        (
            deque([True, False]),
            [(106, 396)],
            [(106, 396, 0), (400, 150, 0)],
        ),
    ],
    ids=("card-rejected", "target-rejected"),
)
def test_readable_spell_batch_stops_after_rejected_dispatch(
    dispatch_results: deque[bool],
    expected_taps: list[tuple[int, int]],
    expected_attempts: list[tuple[int, int, int]],
) -> None:
    freeze = card_template(119)
    active = battle_bar_frame([(100, freeze)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted))),
        observed_results=dispatch_results,
    )
    events: list[tuple[str, Mapping[str, object]]] = []

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
        spell_count_reader=ScriptedSpellCountReader(
            deque([(4, [1.0]), (4, [1.0])])
        ),
    ).execute(
        all_spell_program(freeze=[[800, 300]]),
        np.zeros_like(active),
        FakeToken(),
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == expected_taps
    assert session.observed_attempts == expected_attempts
    assert session.capture_count == 3
    assert not [event for event in events if event[0] == "spell_detected"]


def test_readable_spell_batch_cancellation_between_casts_stops_later_input() -> None:
    class CancelBetweenCastsToken(FakeToken):
        def wait(self, seconds: float) -> None:
            super().wait(seconds)
            if len(self.waits) == 2:
                self.cancelled = True

    freeze = card_template(120)
    active = battle_bar_frame([(100, freeze)])
    session = ScriptedCaptureSession(frames=deque([encode_png(active)]))
    token = CancelBetweenCastsToken()

    with pytest.raises(RuntimeError, match="cancelled"):
        DeploymentExecutor(
            session,
            DynamicAssets(spells={"bang.png": freeze}),
            spell_count_reader=ScriptedSpellCountReader(
                deque([(4, [1.0]), (4, [1.0])])
            ),
        ).execute(
            all_spell_program(freeze=[[800, 300], [1000, 300]]),
            np.zeros_like(active),
            token,
            battle_frame_provider=session.battle_frame,
        )

    assert token.waits == [0.06, 0.06]
    assert session.taps == [(106, 396), (400, 150)]
    assert session.observed_attempts == [(106, 396, 0), (400, 150, 0)]
    assert session.capture_count == 1


def test_readable_spell_batch_rejects_cumulative_overflow_before_card_selection() -> None:
    freeze = card_template(121)
    active = battle_bar_frame([(100, freeze)])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, active)))
    )
    reader = ScriptedSpellCountReader(
        deque([(19, [1.0, 1.0]), (2, [1.0]), (2, [1.0])])
    )

    with pytest.raises(DeploymentSafetyError, match="batch would exceed 20"):
        DeploymentExecutor(
            session,
            DynamicAssets(spells={"bang.png": freeze}),
            spell_count_reader=reader,
        ).execute(
            all_spell_program(freeze=[[800, 300]]),
            np.zeros_like(active),
            FakeToken(),
            battle_frame_provider=session.battle_frame,
        )

    assert session.capture_count == 2
    assert session.observed_attempts == [
        (106, 396, 0),
        *[(400, 150, 0)] * 19,
    ]
    assert len(session.taps) == 20


def test_all_spells_does_not_stop_on_one_transient_empty_scan() -> None:
    freeze = card_template(13)
    active = battle_bar_frame([(100, freeze)])
    empty = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, empty, active, empty, empty)))
    )
    events: list[tuple[str, Mapping[str, object]]] = []

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"bang.png": freeze}),
    ).execute(
        all_spell_program(freeze=[[1200, 600]]),
        np.zeros_like(active),
        FakeToken(),
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [
        (106, 396),
        (600, 300),
        (106, 396),
        (600, 300),
    ]
    assert session.capture_count == 5
    assert events[-1] == ("spell_slots_depleted", {"drop_count": 2})


def test_all_spells_deduplicates_alias_templates_at_one_center() -> None:
    spell = card_template(20)
    active = battle_bar_frame([(100, spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(
            spells={"haste_spell.png": spell, "clone_spell.png": spell.copy()}
        ),
    ).execute(
        all_spell_program(),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150)]


def test_all_spells_reuses_the_detected_frame_for_the_target_tap() -> None:
    spell = card_template(21)
    active = battle_bar_frame([(100, spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"haste_spell.png": spell}),
    ).execute(
        all_spell_program(),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150)]
    assert session.capture_count == 3


def test_all_spells_does_not_add_an_extra_delay_after_each_drop() -> None:
    spell = card_template(22)
    active = battle_bar_frame([(100, spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )
    token = FakeToken()

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"haste_spell.png": spell}),
    ).execute(
        all_spell_program(),
        np.zeros_like(active),
        token,
        battle_frame_provider=session.battle_frame,
    )

    assert token.waits == [0.08, 0.25]


def test_all_spells_selects_distinct_cards_from_left_to_right() -> None:
    left_spell = card_template(30)
    right_spell = card_template(31)
    both = battle_bar_frame([(100, left_spell), (300, right_spell)])
    right_only = battle_bar_frame([(300, right_spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (both, right_only, depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(
            spells={
                "lightning_spell.png": right_spell,
                "healing_spell.png": left_spell,
            }
        ),
    ).execute(
        all_spell_program(),
        np.zeros_like(both),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150), (306, 396), (500, 150)]


@pytest.mark.parametrize("spell_name", ["bang.png", "frost_spell.png"])
def test_freeze_family_spells_use_freeze_targets(spell_name: str) -> None:
    spell = card_template(40)
    active = battle_bar_frame([(100, spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(spells={spell_name: spell}),
    ).execute(
        all_spell_program(freeze=[[1200, 600]]),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (600, 300)]


def test_non_freeze_spell_targets_cycle_through_rage_points() -> None:
    spell = card_template(50)
    active = battle_bar_frame([(100, spell)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (*([active] * 3), depleted, depleted)))
    )

    DeploymentExecutor(
        session,
        DynamicAssets(spells={"jump_spell.png": spell}),
    ).execute(
        all_spell_program(),
        np.zeros_like(active),
        FakeToken(),
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps[1::2] == [(400, 150), (500, 150), (400, 150)]


def test_all_spells_recaptures_after_generation_rejects_the_detected_card() -> None:
    stale_freeze = card_template(51)
    fresh_haste = card_template(52)
    stale = battle_bar_frame([(100, stale_freeze)])
    fresh = battle_bar_frame([(300, fresh_haste)])
    depleted = battle_bar_frame([])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (stale, fresh, depleted, depleted))),
        observed_results=deque([False, True, True]),
    )
    token = FakeToken()

    DeploymentExecutor(
        session,
        DynamicAssets(
            spells={
                "bang.png": stale_freeze,
                "haste_spell.png": fresh_haste,
            }
        ),
    ).execute(
        all_spell_program(rage=[[800, 300]], freeze=[[1200, 600]]),
        np.zeros_like(stale),
        token,
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(306, 396), (400, 150)]
    assert session.observed_attempts == [
        (106, 396, 0),
        (306, 396, 1),
        (400, 150, 1),
    ]
    assert session.provider_allow_opponent == [True, True, False, False]


def test_all_spells_capture_decode_failure_fails_closed_and_reports_event() -> None:
    session = ScriptedCaptureSession(frames=deque([b"not a png"]))
    events: list[tuple[str, Mapping[str, object]]] = []

    with pytest.raises(DeploymentSafetyError, match="capture"):
        DeploymentExecutor(
            session,
            DynamicAssets(spells={"haste_spell.png": card_template(60)}),
        ).execute(
            all_spell_program(),
            battle_bar_frame([]),
            FakeToken(),
            event_observer=lambda phase, details: events.append((phase, details)),
            battle_frame_provider=session.battle_frame,
        )

    assert session.taps == []
    assert events[-1][0] == "deployment_safety_failed"


def test_all_spells_cancellation_before_capture_causes_no_input() -> None:
    session = ScriptedCaptureSession(frames=deque([encode_png(battle_bar_frame([]))]))

    with pytest.raises(RuntimeError, match="cancelled"):
        DeploymentExecutor(
            session,
            DynamicAssets(spells={"haste_spell.png": card_template(70)}),
        ).execute(
            all_spell_program(),
            battle_bar_frame([]),
            FakeToken(cancelled=True),
            battle_frame_provider=session.battle_frame,
        )

    assert session.capture_count == 0
    assert session.taps == []


def test_all_spells_rejects_unsafe_target_before_capture_or_input() -> None:
    session = ScriptedCaptureSession(frames=deque([encode_png(battle_bar_frame([]))]))
    executor = DeploymentExecutor(
        session,
        DynamicAssets(spells={"haste_spell.png": card_template(80)}),
        gem_exclusions=(Rect(790, 290, 810, 310),),
    )

    with pytest.raises(DeploymentSafetyError, match="gem"):
        executor.execute(
            all_spell_program(rage=[[800, 300]]), battle_bar_frame([]), FakeToken()
        )

    assert session.capture_count == 0
    assert session.taps == []


def test_all_spells_rejects_a_dynamic_slot_inside_a_gem_exclusion() -> None:
    spell = card_template(81)
    active = battle_bar_frame([(100, spell)])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (active, battle_bar_frame([]))))
    )
    executor = DeploymentExecutor(
        session,
        DynamicAssets(spells={"haste_spell.png": spell}),
        gem_exclusions=(Rect(200, 780, 230, 820),),
    )

    with pytest.raises(DeploymentSafetyError, match="gem"):
        executor.execute(
            all_spell_program(),
            np.zeros_like(active),
            FakeToken(),
            battle_frame_provider=session.battle_frame,
        )

    assert session.taps == []


def test_all_spells_fails_if_a_slot_remains_active_after_twenty_drops() -> None:
    spell = card_template(90)
    active = battle_bar_frame([(100, spell)])
    session = ScriptedCaptureSession(
        frames=deque(encode_png(active) for _ in range(21))
    )

    with pytest.raises(DeploymentSafetyError, match="20"):
        DeploymentExecutor(
            session,
            DynamicAssets(spells={"haste_spell.png": spell}),
        ).execute(
            all_spell_program(),
            np.zeros_like(active),
            FakeToken(),
            battle_frame_provider=session.battle_frame,
        )

    assert len(session.taps) == 40
    assert session.capture_count == 21


def test_all_hero_abilities_tap_each_deployed_slot_after_delay() -> None:
    living = card_template(100)
    dead = card_template(101)
    initial = battle_bar_frame([(100, living), (300, dead)])
    post_delay = initial.copy()
    post_delay[390:402, 300:312] = card_template(101, colored=False)
    session = ScriptedCaptureSession(frames=deque([encode_png(post_delay)]))
    token = FakeToken()
    events: list[tuple[str, Mapping[str, object]]] = []
    program = DeploymentProgram.model_validate(
        {
            "name": "hero-abilities",
            "coordinate_sets": {"@heroes": [[800, 300]]},
            "actions": [
                {"type": "drop_hero", "hero_name": "all", "coords": "@heroes"},
                {"type": "delay", "time_ms": 2000},
                {"type": "use_ability", "hero_name": "all"},
            ],
        }
    )

    DeploymentExecutor(
        session,
        DynamicAssets(heroes={"queen.png": living, "king.png": dead}),
    ).execute(
        program,
        initial,
        token,
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert token.waits.count(2.0) == 1
    assert session.taps == [
        (106, 396),
        (400, 150),
        (306, 396),
        (400, 150),
        (106, 396),
        (306, 396),
    ]
    assert events[-1] == ("hero_ability_completed", {"activated": 2, "skipped": 0})


def test_all_hero_abilities_tap_recorded_slots_when_card_art_changes() -> None:
    queen = card_template(110)
    king = card_template(111)
    initial = battle_bar_frame([(100, queen), (300, king)])
    post_delay = battle_bar_frame(
        [(100, card_template(112)), (300, card_template(113))]
    )
    session = ScriptedCaptureSession(frames=deque([encode_png(post_delay)]))
    token = FakeToken()
    events: list[tuple[str, Mapping[str, object]]] = []
    program = DeploymentProgram.model_validate(
        {
            "name": "hero-card-art-changed",
            "coordinate_sets": {"@heroes": [[800, 300]]},
            "actions": [
                {"type": "drop_hero", "hero_name": "all", "coords": "@heroes"},
                {"type": "delay", "time_ms": 2000},
                {"type": "use_ability", "hero_name": "all"},
            ],
        }
    )

    DeploymentExecutor(
        session,
        DynamicAssets(heroes={"queen.png": queen, "king.png": king}),
    ).execute(
        program,
        initial,
        token,
        event_observer=lambda phase, details: events.append((phase, details)),
        battle_frame_provider=session.battle_frame,
    )

    assert token.waits.count(2.0) == 1
    assert session.taps == [
        (106, 396),
        (400, 150),
        (306, 396),
        (400, 150),
        (106, 396),
        (306, 396),
    ]
    assert events[-1] == ("hero_ability_completed", {"activated": 2, "skipped": 0})


def test_all_hero_abilities_recapture_and_retry_recorded_slot_after_rejection() -> None:
    hero = card_template(102)
    initial = battle_bar_frame([(100, hero)])
    stale = initial.copy()
    fresh = battle_bar_frame([(300, hero)])
    session = ScriptedCaptureSession(
        frames=deque(map(encode_png, (stale, fresh))),
        observed_results=deque([False, True]),
    )
    token = FakeToken()
    program = DeploymentProgram.model_validate(
        {
            "name": "hero-generation-retry",
            "coordinate_sets": {"@heroes": [[800, 300]]},
            "actions": [
                {"type": "drop_hero", "hero_name": "all", "coords": "@heroes"},
                {"type": "delay", "time_ms": 2000},
                {"type": "use_ability", "hero_name": "all"},
            ],
        }
    )

    DeploymentExecutor(
        session,
        DynamicAssets(heroes={"queen.png": hero}),
    ).execute(
        program,
        initial,
        token,
        battle_frame_provider=session.battle_frame,
    )

    assert session.taps == [(106, 396), (400, 150), (106, 396)]
    assert session.observed_attempts == [(106, 396, 0), (106, 396, 1)]
    assert session.provider_allow_opponent == [False, False]


@pytest.mark.parametrize("dynamic_action", ["spells", "hero_abilities"])
def test_dynamic_battle_frame_safety_failure_reports_and_withholds_dependent_taps(
    dynamic_action: str,
) -> None:
    card = card_template(103)
    initial = battle_bar_frame([(100, card)])
    session = ScriptedCaptureSession()
    events: list[tuple[str, Mapping[str, object]]] = []

    if dynamic_action == "spells":
        program = all_spell_program()
        assets = DynamicAssets(spells={"haste_spell.png": card})
        expected_taps: list[tuple[int, int]] = []
    else:
        program = DeploymentProgram.model_validate(
            {
                "name": "unsafe-hero-frame",
                "coordinate_sets": {"@heroes": [[800, 300]]},
                "actions": [
                    {"type": "drop_hero", "hero_name": "all", "coords": "@heroes"},
                    {"type": "delay", "time_ms": 2000},
                    {"type": "use_ability", "hero_name": "all"},
                ],
            }
        )
        assets = DynamicAssets(heroes={"queen.png": card})
        expected_taps = [(106, 396), (400, 150)]

    def reject_frame(
        _token: FakeToken,
        *,
        allow_opponent: bool,
    ) -> tuple[NDArray[np.uint8], int]:
        del allow_opponent
        raise DeploymentSafetyError("Fresh deployment frame is not a confirmed battle scene")

    with pytest.raises(DeploymentSafetyError, match="confirmed battle"):
        DeploymentExecutor(session, assets).execute(
            program,
            initial,
            token=FakeToken(),
            event_observer=lambda phase, details: events.append((phase, details)),
            battle_frame_provider=reject_frame,
        )

    assert session.taps == expected_taps
    assert session.observed_attempts == []
    assert events[-1][0] == "deployment_safety_failed"


def test_all_hero_abilities_require_an_immediately_preceding_delay() -> None:
    hero = card_template(110)
    initial = battle_bar_frame([(100, hero)])
    session = ScriptedCaptureSession()
    program = DeploymentProgram.model_validate(
        {
            "name": "missing-ability-delay",
            "actions": [{"type": "use_ability", "hero_name": "all"}],
        }
    )

    with pytest.raises(DeploymentSafetyError, match="2000"):
        DeploymentExecutor(
            session,
            DynamicAssets(heroes={"queen.png": hero}),
        ).execute(program, initial, FakeToken())

    assert session.capture_count == 0
    assert session.taps == []


@pytest.mark.parametrize("time_ms", [1999, 2001])
def test_all_hero_abilities_reject_an_incorrect_preceding_delay(time_ms: int) -> None:
    hero = card_template(111)
    initial = battle_bar_frame([(100, hero)])
    session = ScriptedCaptureSession()
    token = FakeToken()
    program = DeploymentProgram.model_validate(
        {
            "name": "incorrect-ability-delay",
            "actions": [
                {"type": "delay", "time_ms": time_ms},
                {"type": "use_ability", "hero_name": "all"},
            ],
        }
    )

    with pytest.raises(DeploymentSafetyError, match="2000"):
        DeploymentExecutor(
            session,
            DynamicAssets(heroes={"queen.png": hero}),
        ).execute(program, initial, token)

    assert token.waits == []
    assert session.capture_count == 0
    assert session.taps == []


def test_named_hero_ability_still_executes_without_an_all_ability_delay() -> None:
    hero = card_template(112)
    initial = battle_bar_frame([(100, hero)])
    session = ScriptedCaptureSession()
    program = DeploymentProgram.model_validate(
        {
            "name": "named-ability",
            "actions": [{"type": "use_ability", "hero_name": "queen.png"}],
        }
    )

    DeploymentExecutor(
        session,
        DynamicAssets(heroes={"queen.png": hero}),
    ).execute(program, initial, FakeToken())

    assert session.capture_count == 0
    assert session.taps == [(106, 396)]
