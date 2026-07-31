import json
from pathlib import Path

import pytest

from autococ.deployment.catalog import (
    BUILTIN_ICONS,
    DeploymentCatalog,
    _offset_builtin_points,
)
from autococ.deployment.models import (
    DelayAction,
    Direction,
    DropSpellAction,
    UseAbilityAction,
)

ASSET_ROOT = Path(__file__).parents[2] / "assets"


def test_loads_each_supported_builtin_from_project_owned_defaults() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    programs = [
        catalog.load_builtin(name, Direction.TOP_RIGHT)
        for name in ("dragon", "super_dragon", "electro_dragon")
    ]

    assert [program.name for program in programs] == [
        "dragon",
        "super_dragon",
        "electro_dragon",
    ]
    assert programs[2].actions[0].troop_name == "ballon.png"


def test_builtin_ends_with_dynamic_spell_and_ability_pass() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    program = catalog.load_builtin("electro_dragon", Direction.TOP_LEFT)

    assert [action.type for action in program.actions][-5:] == [
        "drop_siege",
        "drop_hero",
        "drop_spell",
        "delay",
        "use_ability",
    ]
    spell, delay, ability = program.actions[-3:]
    assert isinstance(spell, DropSpellAction) and spell.spell_name == "all"
    assert spell.coords == "@rage"
    assert isinstance(delay, DelayAction) and delay.time_ms == 2_000
    assert isinstance(ability, UseAbilityAction) and ability.hero_name == "all"


@pytest.mark.parametrize("name", BUILTIN_ICONS)
@pytest.mark.parametrize("direction", Direction)
def test_all_builtin_spell_actions_have_non_empty_target_sets(
    name: str,
    direction: Direction,
) -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    program = catalog.load_builtin(name, direction)

    spell = next(
        action
        for action in program.actions
        if isinstance(action, DropSpellAction) and action.spell_name == "all"
    )
    assert program.coordinate_sets.get(spell.coords), f"{name}/{direction.value}"


@pytest.mark.parametrize(
    ("direction", "dx", "dy"),
    [
        (Direction.TOP_LEFT, -24, -24),
        (Direction.TOP_RIGHT, 24, -24),
        (Direction.BOTTOM_LEFT, -24, 24),
        (Direction.BOTTOM_RIGHT, 24, 24),
    ],
)
def test_builtin_offsets_only_boundary_deployment_points(
    direction: Direction,
    dx: int,
    dy: int,
) -> None:
    raw = json.loads((ASSET_ROOT / "defaults" / "coords.json").read_text())
    source = raw["CUSTOM_COORDS"]["electro_dragon"][direction.value]
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    program = catalog.load_builtin("electro_dragon", direction)

    for role in ("balloons", "troops", "heroes"):
        expected = tuple(
            (min(max(x + dx, 0), 1599), min(max(y + dy, 0), 899))
            for x, y in source[role]
        )
        assert program.coordinate_sets[f"@{role}"] == expected
        assert all(
            0 <= x <= 1599 and 0 <= y <= 899
            for x, y in program.coordinate_sets[f"@{role}"]
        )
    assert program.coordinate_sets["@rage"] == tuple(map(tuple, source["rage"]))
    assert program.coordinate_sets["@freeze"] == tuple(map(tuple, source["freeze"]))


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (Direction.TOP_LEFT, [[0, 0], [1575, 875]]),
        (Direction.TOP_RIGHT, [[24, 0], [1599, 875]]),
        (Direction.BOTTOM_LEFT, [[0, 24], [1575, 899]]),
        (Direction.BOTTOM_RIGHT, [[24, 24], [1599, 899]]),
    ],
)
def test_offset_helper_clamps_both_viewport_corners_in_every_direction(
    direction: Direction,
    expected: list[list[int]],
) -> None:
    assert _offset_builtin_points(
        "troops",
        [[0, 0], [1599, 899]],
        direction,
    ) == expected


def test_rejects_unknown_builtin_name() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    with pytest.raises(ValueError, match="Unknown built-in"):
        catalog.load_builtin("smart", Direction.TOP_RIGHT)


def test_loads_a_custom_program_and_rejects_missing_template(tmp_path: Path) -> None:
    custom_path = tmp_path / "custom.json"
    custom_path.write_text(
        json.dumps(
            {
                "combos": [
                    {
                        "id": "safe",
                        "name": "Safe",
                        "actions": [
                            {
                                "type": "drop_troop",
                                "troop_name": "dragon.png",
                                "count": 1,
                                "coords": "@custom",
                                "custom_points": [[800, 450]],
                            }
                        ],
                    },
                    {
                        "id": "missing",
                        "name": "Missing",
                        "actions": [
                            {
                                "type": "drop_spell",
                                "spell_name": "not-project-owned.png",
                                "coords": "@custom",
                                "custom_points": [[800, 450]],
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    program = catalog.load_custom(custom_path, "safe")

    assert program.name == "Safe"
    with pytest.raises(ValueError, match="Missing project-owned template"):
        catalog.load_custom(custom_path, "missing")


def test_shipped_custom_combo_requires_explicit_coordinate_context() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")
    path = ASSET_ROOT / "defaults" / "custom_combos.json"

    with pytest.raises(ValueError, match="explicit coordinate context"):
        catalog.load_custom(path, "combo_edrag_3_star")

    program = catalog.load_custom(
        path,
        "combo_edrag_3_star",
        direction=Direction.TOP_RIGHT,
        coordinate_profile="electro_dragon",
    )

    assert program.coordinate_sets["@troops"]
    assert program.coordinate_sets["@heroes"]
    custom_actions = [
        action for action in program.actions if getattr(action, "coords", None) == "@custom"
    ]
    assert [action.custom_points for action in custom_actions] == [
        ((800, 450),),
        ((800, 450),),
    ]
