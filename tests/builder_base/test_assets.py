from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

import autococ.builder_base as builder_base
from autococ.builder_base.assets import (
    ATTACK_DIGIT_FILENAMES,
    CARD_ARROW_FILENAMES,
    TEMPLATE_FILENAMES,
    BuilderBaseAssetRegistry,
)

PROJECT_ROOT = Path(__file__).parents[2]
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"


@pytest.fixture
def template_root(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "templates"
    root.mkdir()
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    for filename in TEMPLATE_FILENAMES.values():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    for filename in ATTACK_DIGIT_FILENAMES.values():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    for filename in CARD_ARROW_FILENAMES.values():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    yield root


def test_registry_exposes_only_builder_base_owned_template_roles() -> None:
    assert TEMPLATE_FILENAMES == {
        "home_attack": "start_attack_n.png",
        "menu_attack": "attack_button.png",
        "menu_find": "find_match_n.png",
        "battle_end": "end_battle.png",
        "result_return": "return_home_n.png",
        "battle_copter": "battle_copter.png",
        "battle_machine": "battle_machine.png",
        "battle_copter_active": "battle_copter_a.png",
        "battle_machine_active": "battle_machine_a.png",
    }
    assert CARD_ARROW_FILENAMES == {"switch_machine": "switch_machine.png"}
    assert {
        **{digit: f"digits/attack/{digit}.png" for digit in range(10)},
        "percent": "digits/attack/pt.png",
    } == ATTACK_DIGIT_FILENAMES


def test_registry_rejects_missing_required_file(template_root: Path) -> None:
    (template_root / "battle_copter.png").unlink()

    with pytest.raises(ValueError, match="battle_copter"):
        BuilderBaseAssetRegistry(template_root).validate()


def test_registry_rejects_non_file_paths(template_root: Path) -> None:
    (template_root / "end_battle.png").unlink()
    (template_root / "end_battle.png").mkdir()

    with pytest.raises(ValueError, match="battle_end"):
        BuilderBaseAssetRegistry(template_root).validate()


def test_registry_does_not_keep_a_partial_cache_after_a_load_error(
    template_root: Path,
) -> None:
    registry = BuilderBaseAssetRegistry(template_root)
    (template_root / "digits" / "attack" / "5.png").unlink()

    with pytest.raises(ValueError, match="5"):
        registry.validate()
    with pytest.raises(ValueError, match="5"):
        _ = registry.attack_digits


def test_registry_caches_arrays_with_immutable_backing_storage() -> None:
    registry = BuilderBaseAssetRegistry(TEMPLATE_ROOT)

    templates = registry.validate()

    assert registry.validate() is templates
    assert templates["home_attack"].flags.writeable is False
    with pytest.raises(TypeError):
        templates["unexpected"] = templates["home_attack"]  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        templates["home_attack"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="WRITEABLE"):
        templates["home_attack"].setflags(write=True)


def test_registry_exposes_named_template_groups() -> None:
    registry = BuilderBaseAssetRegistry(TEMPLATE_ROOT)

    assert set(registry.scene_templates) == {
        "home_attack",
        "menu_attack",
        "menu_find",
        "battle_end",
        "result_return",
    }
    assert set(registry.attack_digits) == {*range(10), "percent"}
    assert set(registry.card_arrows) == {"switch_machine"}
    assert set(registry.machines) == {"battle_copter", "battle_machine"}
    assert set(registry.active_machines) == {
        "battle_copter_active",
        "battle_machine_active",
    }


def test_package_exports_task_one_interfaces() -> None:
    assert builder_base.BuilderBaseAssetRegistry is BuilderBaseAssetRegistry
    assert builder_base.BuilderScene.__name__ == "BuilderScene"
    assert builder_base.BuilderObservation.__name__ == "BuilderObservation"
    assert builder_base.BuilderBaseVision.__name__ == "BuilderBaseVision"
    assert builder_base.BuilderDamageReader.__name__ == "BuilderDamageReader"
