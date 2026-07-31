from typing import Any

import pytest
from pydantic import ValidationError

from autococ.deployment.catalog import BUILTIN_ICONS
from autococ.deployment.models import DeploymentProgram, DropSpellAction


def troop_action(**overrides: Any) -> dict[str, Any]:
    return {
        "type": "drop_troop",
        "troop_name": "dragon.png",
        "count": 1,
        "coords": "@troops",
        **overrides,
    }


@pytest.mark.parametrize("count", [0, -2, 101])
def test_rejects_invalid_troop_counts(count: int) -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [troop_action(count=count)]})


def test_accepts_all_remaining_troops() -> None:
    program = DeploymentProgram.model_validate({"actions": [troop_action(count=-1)]})

    assert program.actions[0].count == -1


def test_accepts_all_siege_at_heroes() -> None:
    program = DeploymentProgram.model_validate(
        {"actions": [{"type": "drop_siege", "siege_name": "all", "coords": "@heroes"}]}
    )

    action = program.actions[0]
    assert action.type == "drop_siege"
    assert action.siege_name == "all"
    assert action.coords == "@heroes"


def test_all_is_the_only_spell_sentinel() -> None:
    action = DropSpellAction(type="drop_spell", spell_name="all", coords="@rage")
    assert action.spell_name == "all"
    with pytest.raises(ValidationError):
        DropSpellAction(type="drop_spell", spell_name="../all", coords="@rage")


def test_rejects_path_like_siege_template_name() -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate(
            {
                "actions": [
                    {
                        "type": "drop_siege",
                        "siege_name": "templates/siege.png",
                        "coords": "@heroes",
                    }
                ]
            }
        )


@pytest.mark.parametrize("time_ms", [-1, 30_001])
def test_rejects_delay_outside_safe_range(time_ms: int) -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [{"type": "delay", "time_ms": time_ms}]})


def test_rejects_more_than_200_actions() -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [troop_action() for _ in range(201)]})


@pytest.mark.parametrize("coords", ["@invalid", "troops", "@heroes[0]"])
def test_rejects_unknown_coordinate_references(coords: str) -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [troop_action(coords=coords)]})


@pytest.mark.parametrize("points", [[[-1, 0]], [[1600, 0]], [[0, 900]]])
def test_rejects_custom_points_outside_reference_viewport(
    points: list[list[int]],
) -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate(
            {
                "actions": [
                    troop_action(coords="@custom", custom_points=points),
                ]
            }
        )


def test_rejects_unknown_fields_and_blank_template_names() -> None:
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [troop_action(unexpected=True)]})
    with pytest.raises(ValidationError):
        DeploymentProgram.model_validate({"actions": [troop_action(troop_name="")]})


def test_program_schema_and_builtin_catalog_are_immutable() -> None:
    program = DeploymentProgram.model_validate(
        {"coordinate_sets": {"@troops": [[800, 450]]}, "actions": [troop_action()]}
    )

    with pytest.raises(ValidationError):
        program.name = "changed"
    with pytest.raises(TypeError):
        BUILTIN_ICONS["dragon"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        BUILTIN_ICONS["dragon"]["troops"] = "anything.png"  # type: ignore[index]
    with pytest.raises(TypeError):
        program.coordinate_sets["@troops"] = ()  # type: ignore[index]


def test_nested_action_and_program_collections_cannot_be_mutated() -> None:
    program = DeploymentProgram.model_validate(
        {
            "coordinate_sets": {"@troops": [[800, 450]]},
            "actions": [
                troop_action(coords="@custom", custom_points=[[800, 450]]),
                {"type": "use_ability", "hero_name": "gq.png", "hero_names": ["gq.png"]},
            ],
        }
    )
    troop, ability = program.actions
    assert troop.custom_points == ((800, 450),)
    assert ability.hero_names == ("gq.png",)

    with pytest.raises(AttributeError):
        program.actions.append(troop)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        troop.custom_points.append((1, 1))  # type: ignore[union-attr]
    with pytest.raises(TypeError):
        troop.custom_points[0][0] = 1  # type: ignore[index]
    with pytest.raises(AttributeError):
        ability.hero_names.append("king.png")  # type: ignore[union-attr]
    assert troop.custom_points == ((800, 450),)
    assert ability.hero_names == ("gq.png",)


def test_default_coordinate_sets_is_immutable() -> None:
    program = DeploymentProgram.model_validate(
        {"actions": [{"type": "delay", "time_ms": 0}]}
    )

    with pytest.raises(TypeError):
        program.coordinate_sets["@troops"] = ((800, 450),)  # type: ignore[index]
