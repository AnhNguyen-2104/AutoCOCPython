from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

import autococ.main_village as main_village
import autococ.main_village.assets as assets
from autococ.main_village.assets import (
    REQUIRED_TEMPLATES,
    RESULT_RESOURCE_TEMPLATES,
    MainVillageAssetRegistry,
)

EXPECTED_TEMPLATES = {
    "home_attack": "attack_button.png",
    "match_find": "find_match.png",
    "match_find_disabled": "find_match_n.png",
    "opponent_next": "next_button.png",
    "battle_end": "end_battle.png",
    "battle_surrender": "surrender.png",
    "result_return": "return_home.png",
    "army_title": "main_army_title.png",
    "army_attack": "main_army_attack.png",
}
EXPECTED_RESULT_RESOURCE_TEMPLATES = {
    "gold": "icon_gold.png",
    "elixir": "icon_elixir.png",
    "dark_elixir": "icon_de.png",
}


@pytest.fixture
def template_root(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "assets" / "templates"
    root.mkdir(parents=True)
    image = np.array(
        [
            [[0, 0, 0], [255, 255, 255]],
            [[255, 255, 255], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )
    for filename in REQUIRED_TEMPLATES.values():
        assert cv2.imwrite(str(root / filename), image)
    yield root


def test_registry_requires_exact_project_owned_roles() -> None:
    assert REQUIRED_TEMPLATES == EXPECTED_TEMPLATES


def test_registry_uses_exact_result_resource_icon_mapping() -> None:
    assert RESULT_RESOURCE_TEMPLATES == EXPECTED_RESULT_RESOURCE_TEMPLATES


def test_project_result_resource_icons_are_decoded_and_immutable() -> None:
    project_root = Path(__file__).parents[2]
    registry = MainVillageAssetRegistry(project_root / "assets" / "templates")

    icons = registry.result_resource_templates()

    assert set(icons) == set(EXPECTED_RESULT_RESOURCE_TEMPLATES)
    assert all(icon.size > 0 for icon in icons.values())
    with pytest.raises(TypeError):
        icons["other"] = icons["gold"]  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        icons["gold"][0, 0, 0] = 1


def test_registry_requires_every_role(template_root: Path) -> None:
    (template_root / REQUIRED_TEMPLATES["opponent_next"]).unlink()

    with pytest.raises(ValueError, match="opponent_next"):
        MainVillageAssetRegistry(template_root).validate()


def test_registry_rejects_unreadable_image(template_root: Path) -> None:
    (template_root / REQUIRED_TEMPLATES["battle_end"]).write_text(
        "not a png",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="battle_end"):
        MainVillageAssetRegistry(template_root).validate()


def test_registry_rejects_path_escaping_template_root(
    template_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "outside.png"
    assert cv2.imwrite(str(outside), np.eye(2, dtype=np.uint8))
    escaping_roles = dict(REQUIRED_TEMPLATES)
    escaping_roles["home_attack"] = "../../outside.png"
    monkeypatch.setattr(assets, "REQUIRED_TEMPLATES", escaping_roles)

    with pytest.raises(ValueError, match="home_attack"):
        MainVillageAssetRegistry(template_root).validate()


def test_registry_exposes_read_only_decoded_templates(template_root: Path) -> None:
    registry = MainVillageAssetRegistry(template_root)

    templates = registry.validate()
    second_validation = registry.validate()

    assert set(templates) == set(REQUIRED_TEMPLATES)
    assert second_validation is templates
    with pytest.raises(TypeError):
        templates["extra"] = templates["home_attack"]  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        templates["home_attack"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="WRITEABLE"):
        templates["home_attack"].setflags(write=True)


def test_project_army_review_templates_are_decoded_and_immutable() -> None:
    project_root = Path(__file__).parents[2]
    templates = MainVillageAssetRegistry(project_root / "assets" / "templates").validate()

    assert templates["army_title"].size > 0
    assert templates["army_attack"].size > 0
    assert not templates["army_title"].flags.writeable
    assert not templates["army_attack"].flags.writeable


def test_deployment_hero_templates_cover_current_main_village_heroes(
    template_root: Path,
) -> None:
    hero_filenames = {"q.png", "qg.png", "k.png", "r.png", "dragon_duke.png", "ht.png"}
    image = np.array(
        [
            [[0, 0, 0], [255, 255, 255]],
            [[255, 255, 255], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )
    for filename in hero_filenames:
        assert cv2.imwrite(str(template_root / filename), image)

    templates = MainVillageAssetRegistry(template_root).deployment_hero_templates()

    assert set(templates) == hero_filenames


def test_deployment_siege_templates_cover_current_main_village_sieges(
    template_root: Path,
) -> None:
    siege_filenames = {
        "wall_wrecker.png",
        "battle_bimp.png",
        "stone_slammer.png",
        "siege_barracks.png",
        "log_launcher.png",
        "flame_flinger.png",
        "battle_drill.png",
        "troop_launcher.png",
        "sky_wagon.png",
    }
    image = np.array(
        [
            [[0, 0, 0], [255, 255, 255]],
            [[255, 255, 255], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )
    for filename in siege_filenames:
        assert cv2.imwrite(str(template_root / filename), image)

    templates = MainVillageAssetRegistry(template_root).deployment_siege_templates()

    assert set(templates) == siege_filenames


def test_spell_registry_is_the_exact_project_allowlist() -> None:
    project_root = Path(__file__).parents[2]
    registry = MainVillageAssetRegistry(project_root / "assets" / "templates")

    assert hasattr(registry, "deployment_spell_templates")
    assert tuple(registry.deployment_spell_templates()) == assets.SPELL_TEMPLATE_FILENAMES
    assert len(assets.SPELL_TEMPLATE_FILENAMES) == 17


def test_package_exports_task_interfaces() -> None:
    assert main_village.MainVillageAssetRegistry is MainVillageAssetRegistry
    assert main_village.REQUIRED_TEMPLATES is REQUIRED_TEMPLATES
    assert main_village.MainScene.__name__ == "MainScene"
    assert main_village.SceneObservation.__name__ == "SceneObservation"
    assert main_village.OpponentResources.__name__ == "OpponentResources"
    assert main_village.Viewport.__name__ == "Viewport"
    assert main_village.MainObservation.__name__ == "MainObservation"
    assert main_village.MainVillageVision.__name__ == "MainVillageVision"
    assert main_village.ResourceDigitReader.__name__ == "ResourceDigitReader"
    assert main_village.MainVillageDevicePort.__name__ == "MainVillageDevicePort"
    assert main_village.MainVillageEngine.__name__ == "MainVillageEngine"
    assert main_village.SafetyStop.__name__ == "SafetyStop"
    assert main_village.meets_resource_thresholds.__name__ == "meets_resource_thresholds"
