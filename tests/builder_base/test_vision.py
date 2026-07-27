from pathlib import Path

import cv2
import numpy as np
import pytest

from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.models import BuilderScene
from autococ.builder_base.vision import BuilderBaseVision, BuilderDamageReader

PROJECT_ROOT = Path(__file__).parents[2]
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"
FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "builder_base"


@pytest.fixture
def assets() -> BuilderBaseAssetRegistry:
    return BuilderBaseAssetRegistry(TEMPLATE_ROOT)


@pytest.fixture
def vision(assets: BuilderBaseAssetRegistry) -> BuilderBaseVision:
    return BuilderBaseVision(assets)


def read_fixture(name: str) -> np.ndarray:
    frame = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
    assert frame is not None
    return frame


@pytest.mark.parametrize(
    ("fixture_name", "expected_scene"),
    [
        ("home_1600x900.png", BuilderScene.HOME),
        ("attack_menu_1600x900.png", BuilderScene.MATCH_MENU),
        ("stage1_prep_1600x900.png", BuilderScene.STAGE1_PREP),
        ("stage2_battle_1600x900.png", BuilderScene.STAGE2_BATTLE),
        ("result_1600x900.png", BuilderScene.RESULT),
    ],
)
def test_live_fixture_scene_mapping(
    assets: BuilderBaseAssetRegistry,
    fixture_name: str,
    expected_scene: BuilderScene,
) -> None:
    frame = cv2.imread(str(FIXTURES / fixture_name), cv2.IMREAD_COLOR)
    assert frame is not None
    assert BuilderBaseVision(assets).observe(frame).scene is expected_scene


def test_live_stage_two_reads_112_percent(vision: BuilderBaseVision) -> None:
    observation = vision.observe(read_fixture("stage2_battle_1600x900.png"))

    assert observation.damage_percent == 112
    assert observation.damage_confidence >= 0.90


def test_live_stage_one_keeps_the_machine_anchor_as_scene_confidence(
    vision: BuilderBaseVision,
) -> None:
    observation = vision.observe(read_fixture("stage1_prep_1600x900.png"))

    assert observation.scene is BuilderScene.STAGE1_PREP
    assert observation.confidence >= 0.90
    assert observation.deployable_cards


def test_damage_reader_ignores_a_distant_digit_before_the_adjacent_percent_run(
    assets: BuilderBaseAssetRegistry,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    digit_one = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "1.png"),
        cv2.IMREAD_COLOR,
    )
    digit_two = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "2.png"),
        cv2.IMREAD_COLOR,
    )
    percent = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "pt.png"),
        cv2.IMREAD_COLOR,
    )
    assert digit_one is not None
    assert digit_two is not None
    assert percent is not None
    frame[660:691, 1350:1364] = digit_one
    frame[660:691, 1470:1484] = digit_one
    frame[660:692, 1484:1505] = digit_two
    frame[660:693, 1505:1533] = percent

    reading = BuilderDamageReader(assets).read(frame)

    assert reading is not None
    assert reading[0] == 12
    assert reading[1] >= 0.90


def test_damage_reader_rejects_a_horizontally_adjacent_digit_on_another_row(
    assets: BuilderBaseAssetRegistry,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    digit_one = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "1.png"),
        cv2.IMREAD_COLOR,
    )
    digit_two = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "2.png"),
        cv2.IMREAD_COLOR,
    )
    percent = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "attack" / "pt.png"),
        cv2.IMREAD_COLOR,
    )
    assert digit_one is not None
    assert digit_two is not None
    assert percent is not None
    frame[610:641, 1456:1470] = digit_one
    frame[660:691, 1470:1484] = digit_one
    frame[660:692, 1484:1505] = digit_two
    frame[660:693, 1505:1533] = percent

    reading = BuilderDamageReader(assets).read(frame)

    assert reading is not None
    assert reading[0] == 12
    assert reading[1] >= 0.90


def test_constant_blank_and_low_confidence_frames_fail_closed(
    vision: BuilderBaseVision,
) -> None:
    observation = vision.observe(np.zeros((900, 1600, 3), dtype=np.uint8))

    assert observation.scene is BuilderScene.UNKNOWN
    assert observation.all_centers() == ()
    assert observation.damage_percent is None
    assert observation.damage_confidence == 0.0


def test_active_machine_is_ambiguous_when_both_roles_are_confidently_present(
    vision: BuilderBaseVision,
) -> None:
    frame = read_fixture("stage2_battle_1600x900.png")
    machine = cv2.imread(str(TEMPLATE_ROOT / "battle_machine_a.png"), cv2.IMREAD_COLOR)
    assert machine is not None
    noisy_machine = machine.copy()
    noise = np.random.default_rng(9).random(machine.shape[:2]) < 0.05
    noisy_machine[noise] = 0
    height, width = noisy_machine.shape[:2]
    frame[100 : 100 + height, 700 : 700 + width] = noisy_machine

    observation = vision.observe(frame)

    assert observation.scene is BuilderScene.STAGE2_BATTLE
    assert observation.ability_center is None


def test_identical_active_machine_instances_are_ambiguous(vision: BuilderBaseVision) -> None:
    frame = read_fixture("stage2_battle_1600x900.png")
    copter = cv2.imread(str(TEMPLATE_ROOT / "battle_copter_a.png"), cv2.IMREAD_COLOR)
    assert copter is not None
    height, width = copter.shape[:2]
    frame[100 : 100 + height, 700 : 700 + width] = copter

    observation = vision.observe(frame)

    assert observation.scene is BuilderScene.STAGE2_BATTLE
    assert observation.ability_center is None


def test_non_reference_builder_frame_is_rejected_before_scene_centers_are_returned(
    vision: BuilderBaseVision,
) -> None:
    with pytest.raises(ValueError, match="1600x900"):
        vision.observe(np.zeros((720, 1280, 3), dtype=np.uint8))


def test_live_control_centers_are_inside_their_visible_control_regions(
    vision: BuilderBaseVision,
) -> None:
    home = vision.observe(read_fixture("home_1600x900.png"))
    menu = vision.observe(read_fixture("attack_menu_1600x900.png"))
    stage_one = vision.observe(read_fixture("stage1_prep_1600x900.png"))
    stage_two = vision.observe(read_fixture("stage2_battle_1600x900.png"))
    result = vision.observe(read_fixture("result_1600x900.png"))

    assert home.attack_center is not None and home.attack_center.y >= 780
    assert menu.find_center is not None and menu.find_center.x >= 1050
    assert stage_one.deployable_cards and all(card.y >= 800 for card in stage_one.deployable_cards)
    assert stage_two.end_center is not None and stage_two.end_center.x <= 220
    assert stage_two.ability_center is not None and stage_two.ability_center.x <= 220
    assert result.return_center is not None and result.return_center.y >= 700
