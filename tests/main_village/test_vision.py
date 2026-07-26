import hashlib
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path

import cv2
import numpy as np
import pytest

from autococ.main_village.assets import MainVillageAssetRegistry
from autococ.main_village.models import (
    MainScene,
    OpponentResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.vision import MainVillageVision, ResourceDigitReader

PROJECT_ROOT = Path(__file__).parents[2]
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "main_village"
FIXTURE_HASHES = {
    "home_1600x900.png": "6909542793ef36132887c6b18d4b9fdddaaeaeaa06fcd137dabf98d76a4d50a9",
    "opponent_1600x900.png": "a063662a9fa2cf59b1ffc8484d3c52cd58eca885c4a154cbc56f5a8619e43d19",
}


def _png(frame: np.ndarray) -> bytes:
    encoded, payload = cv2.imencode(".png", frame)
    assert encoded
    return payload.tobytes()


@pytest.fixture
def vision() -> MainVillageVision:
    registry = MainVillageAssetRegistry(TEMPLATE_ROOT)
    reader = ResourceDigitReader(TEMPLATE_ROOT / "digits")
    return MainVillageVision(registry, resource_reader=reader)


def test_approved_fixture_hashes_are_explicit() -> None:
    actual = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FIXTURE_ROOT.glob("*.png")
    }

    assert actual == FIXTURE_HASHES


def test_observation_models_are_immutable() -> None:
    scene = SceneObservation(MainScene.UNKNOWN, confidence=0.0)
    resources = OpponentResources.unreadable()
    viewport = Viewport(width=1600, height=900)

    with pytest.raises(FrozenInstanceError):
        scene.confidence = 1.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        resources.gold = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        viewport.width = 1  # type: ignore[misc]


def test_observes_home_fixture(vision: MainVillageVision) -> None:
    observation = vision.observe((FIXTURE_ROOT / "home_1600x900.png").read_bytes())

    assert observation.scene is MainScene.HOME


@pytest.mark.parametrize("template_name", ["find_match.png", "find_match_n.png"])
def test_observes_match_menu_from_either_find_button(
    vision: MainVillageVision,
    template_name: str,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    template = cv2.imread(str(TEMPLATE_ROOT / template_name), cv2.IMREAD_COLOR)
    assert template is not None
    frame[300 : 300 + template.shape[0], 600 : 600 + template.shape[1]] = template

    assert vision.observe(_png(frame)).scene is MainScene.MATCH_MENU


def test_observes_opponent_fixture_and_reads_loot(
    vision: MainVillageVision,
) -> None:
    observation = vision.observe(
        (FIXTURE_ROOT / "opponent_1600x900.png").read_bytes()
    )

    assert observation.scene is MainScene.OPPONENT
    assert observation.resources.gold == 482_537
    assert observation.resources.elixir == 491_794
    assert observation.resources.dark_elixir == 3_204
    assert observation.resources.confidence >= 0.85


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((900, 1600, 3), dtype=np.uint8),
        np.full((900, 1600, 3), 127, dtype=np.uint8),
        np.random.default_rng(7).integers(
            0,
            256,
            size=(900, 1600, 3),
            dtype=np.uint8,
        ),
    ],
)
def test_unstructured_frames_are_unknown(
    vision: MainVillageVision,
    frame: np.ndarray,
) -> None:
    assert vision.observe(_png(frame)).scene is MainScene.UNKNOWN


def test_missing_next_prevents_opponent_scene(vision: MainVillageVision) -> None:
    frame = cv2.imread(
        str(FIXTURE_ROOT / "opponent_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None
    frame[:, int(frame.shape[1] * 0.65) :] = 0

    assert vision.observe(_png(frame)).scene is MainScene.BATTLE


def test_return_home_takes_precedence_over_star_templates(
    vision: MainVillageVision,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    return_home = cv2.imread(str(TEMPLATE_ROOT / "return_home.png"), cv2.IMREAD_COLOR)
    star = cv2.imread(str(TEMPLATE_ROOT / "3star.png"), cv2.IMREAD_COLOR)
    assert return_home is not None
    assert star is not None
    frame[600 : 600 + return_home.shape[0], 700 : 700 + return_home.shape[1]] = (
        return_home
    )
    frame[300 : 300 + star.shape[0], 700 : 700 + star.shape[1]] = star

    assert vision.observe(_png(frame)).scene is MainScene.RESULT


def test_low_resource_confidence_returns_no_numbers() -> None:
    reader = ResourceDigitReader(TEMPLATE_ROOT / "digits")
    resources = reader.read(np.zeros((900, 1600, 3), dtype=np.uint8))

    assert resources.confidence < 0.85
    assert resources.gold is None
    assert resources.elixir is None
    assert resources.dark_elixir is None


def test_ambiguous_digit_template_returns_no_numbers(tmp_path: Path) -> None:
    digit_root = tmp_path / "digits"
    shutil.copytree(TEMPLATE_ROOT / "digits", digit_root)
    shutil.copy2(digit_root / "0.png", digit_root / "1.png")
    reader = ResourceDigitReader(digit_root)
    frame = cv2.imread(
        str(FIXTURE_ROOT / "opponent_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None

    resources = reader.read(frame)

    assert resources.gold is None
    assert resources.elixir is None
    assert resources.dark_elixir is None


def test_viewport_comes_from_decoded_frame(vision: MainVillageVision) -> None:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)

    observation = vision.observe(_png(frame))

    assert observation.viewport.width == 800
    assert observation.viewport.height == 450
