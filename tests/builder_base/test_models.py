from dataclasses import FrozenInstanceError

import pytest

from autococ.builder_base.models import (
    BuilderObservation,
    BuilderScene,
    Viewport,
)
from autococ.vision.geometry import Point


def test_builder_scene_values_are_stable() -> None:
    assert {scene.value for scene in BuilderScene} == {
        "home",
        "match_menu",
        "stage1_prep",
        "battle",
        "stage2_battle",
        "result",
        "unknown",
    }


def test_observation_is_frozen_and_returns_centers_in_input_order() -> None:
    attack = Point(10, 20)
    card = Point(30, 40)
    observation = BuilderObservation(
        scene=BuilderScene.HOME,
        confidence=0.99,
        viewport=Viewport(width=1600, height=900),
        attack_center=attack,
        deployable_cards=(card,),
    )

    assert observation.all_centers() == (attack, card)
    with pytest.raises(FrozenInstanceError):
        observation.confidence = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        observation.viewport.width = 1  # type: ignore[misc]
