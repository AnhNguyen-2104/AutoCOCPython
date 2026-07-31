"""Load built-in and user-authored deployment programs without fallbacks."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from autococ.deployment.models import (
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    CoordinateReference,
    DelayAction,
    DeploymentProgram,
    Direction,
    DropHeroAction,
    DropSiegeAction,
    DropSpellAction,
    DropTroopAction,
    UseAbilityAction,
)

BUILTIN_ICONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "dragon": MappingProxyType(
            {"troops": "dragon.png", "rage": "no.png", "freeze": "bang.png"}
        ),
        "super_dragon": MappingProxyType(
            {"troops": "sieurong.png", "rage": "no.png", "freeze": "bang.png"}
        ),
        "electro_dragon": MappingProxyType(
            {
                "balloons": "ballon.png",
                "troops": "rongdien.png",
                "rage": "no.png",
                "freeze": "bang.png",
            }
        ),
    }
)
_BOUNDARY_ROLES = frozenset({"troops", "balloons", "heroes"})
_OUTWARD_OFFSETS = {
    Direction.TOP_LEFT: (-24, -24),
    Direction.TOP_RIGHT: (24, -24),
    Direction.BOTTOM_LEFT: (-24, 24),
    Direction.BOTTOM_RIGHT: (24, 24),
}


def _offset_builtin_points(
    role: str,
    points: list[list[int]],
    direction: Direction,
) -> list[list[int]]:
    if role not in _BOUNDARY_ROLES:
        return points
    dx, dy = _OUTWARD_OFFSETS[direction]
    return [
        [
            min(max(x + dx, 0), REFERENCE_WIDTH - 1),
            min(max(y + dy, 0), REFERENCE_HEIGHT - 1),
        ]
        for x, y in points
    ]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _CustomCombo(_StrictModel):
    id: str
    name: str
    actions: list[dict[str, Any]]


class _CustomComboFile(_StrictModel):
    combos: list[_CustomCombo]


class DeploymentCatalog:
    """Load only bounded, validated coordinate programs and project templates."""

    def __init__(self, defaults_root: Path, template_root: Path) -> None:
        self._defaults_root = self._resolve_directory(defaults_root, "defaults root")
        self._template_root = self._resolve_directory(template_root, "template root")

    def load_builtin(self, name: str, direction: Direction) -> DeploymentProgram:
        if name not in BUILTIN_ICONS:
            raise ValueError(f"Unknown built-in deployment program: {name}")
        coordinates = self._load_builtin_coordinates(name, direction)
        icons = BUILTIN_ICONS[name]
        references: Mapping[str, CoordinateReference] = {
            "troops": "@troops",
            "balloons": "@balloons",
            "heroes": "@heroes",
            "rage": "@rage",
            "freeze": "@freeze",
        }
        actions: list[
            DropTroopAction
            | DropHeroAction
            | DropSiegeAction
            | DropSpellAction
            | DelayAction
            | UseAbilityAction
        ] = []
        for role in ("balloons", "troops"):
            points = coordinates.get(role)
            if not points:
                continue
            actions.append(
                DropTroopAction(
                    type="drop_troop",
                    troop_name=icons[role],
                    count=-1,
                    coords=references[role],
                )
            )
        if coordinates.get("heroes"):
            actions.append(DropSiegeAction(type="drop_siege", siege_name="all", coords="@heroes"))
            actions.append(DropHeroAction(type="drop_hero", hero_name="all", coords="@heroes"))
        for role in ("rage", "freeze"):
            points = coordinates.get(role)
            if not points:
                continue
            actions.append(
                DropSpellAction(
                    type="drop_spell",
                    spell_name=icons[role],
                    coords=references[role],
                )
            )
        coordinate_sets: dict[CoordinateReference, list[list[int]]] = {
            references[role]: points for role, points in coordinates.items() if points
        }
        program = DeploymentProgram.model_validate(
            {
                "name": name,
                "coordinate_sets": coordinate_sets,
                "actions": actions,
            }
        )
        self._validate_program_templates(program)
        return program

    def load_custom(
        self,
        path: Path,
        combo_id: str,
        *,
        direction: Direction | None = None,
        coordinate_profile: str | None = None,
        coordinate_sets: Mapping[CoordinateReference, list[list[int]]] | None = None,
    ) -> DeploymentProgram:
        payload = self._load_json(path, "custom combo file")
        try:
            combos = _CustomComboFile.model_validate(payload).combos
        except ValidationError as error:
            raise ValueError("Invalid custom combo file") from error
        combo = next((candidate for candidate in combos if candidate.id == combo_id), None)
        if combo is None:
            raise ValueError(f"Unknown custom combo: {combo_id}")
        try:
            program = DeploymentProgram.model_validate(
                {"name": combo.name, "actions": combo.actions}
            )
        except ValidationError as error:
            raise ValueError(f"Invalid custom combo: {combo_id}") from error
        requires_context = any(
            isinstance(action, DropTroopAction | DropHeroAction | DropSiegeAction | DropSpellAction)
            and action.coords != "@custom"
            for action in program.actions
        )
        supplied_sets = coordinate_sets
        if requires_context and supplied_sets is None:
            if direction is None or coordinate_profile is None:
                raise ValueError("Custom combo requires explicit coordinate context")
            coordinates = self._load_builtin_coordinates(coordinate_profile, direction)
            references: Mapping[str, CoordinateReference] = {
                "troops": "@troops",
                "balloons": "@balloons",
                "heroes": "@heroes",
                "rage": "@rage",
                "freeze": "@freeze",
            }
            supplied_sets = {
                references[role]: points for role, points in coordinates.items() if points
            }
        if supplied_sets is not None:
            try:
                program = DeploymentProgram.model_validate(
                    {
                        "name": combo.name,
                        "actions": combo.actions,
                        "coordinate_sets": supplied_sets,
                    }
                )
            except ValidationError as error:
                raise ValueError(f"Invalid custom coordinate context: {combo_id}") from error
        self._validate_program_templates(program)
        return program

    def _load_builtin_coordinates(
        self, name: str, direction: Direction
    ) -> Mapping[str, list[list[int]]]:
        payload = self._load_json(self._defaults_root / "coords.json", "coords file")
        if not isinstance(payload, dict):
            raise ValueError("Invalid coords file")
        try:
            values = payload["CUSTOM_COORDS"][name][direction.value]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Missing built-in coordinates for {name}/{direction.value}"
            ) from error
        if not isinstance(values, dict):
            raise ValueError(f"Invalid built-in coordinates for {name}/{direction.value}")
        expected_roles = set(BUILTIN_ICONS[name]) | {"heroes"}
        if set(values) != expected_roles:
            raise ValueError(f"Invalid coordinate roles for {name}/{direction.value}")
        validated: dict[str, list[list[int]]] = {}
        for role, points in values.items():
            validated[role] = _offset_builtin_points(
                role,
                self._validate_reference_points(points, role),
                direction,
            )
        return validated

    @staticmethod
    def _validate_reference_points(value: object, role: str) -> list[list[int]]:
        if not isinstance(value, list):
            raise ValueError(f"Coordinate role {role} must contain a point list")
        points: list[list[int]] = []
        for point in value:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    not isinstance(component, int) or isinstance(component, bool)
                    for component in point
                )
            ):
                raise ValueError(f"Coordinate role {role} contains an invalid point")
            x, y = point
            if not 0 <= x < REFERENCE_WIDTH or not 0 <= y < REFERENCE_HEIGHT:
                raise ValueError(f"Coordinate role {role} contains an out-of-bounds point")
            points.append([x, y])
        return points

    def _validate_program_templates(self, program: DeploymentProgram) -> None:
        for name in self._template_names(program.actions):
            candidate = self._template_root / name
            try:
                if candidate.is_symlink():
                    raise ValueError
                resolved = candidate.resolve(strict=True)
                resolved.relative_to(self._template_root)
                if not resolved.is_file():
                    raise ValueError
            except (OSError, ValueError) as error:
                raise ValueError(f"Missing project-owned template: {name}") from error

    @staticmethod
    def _template_names(
        actions: Iterable[
            DropTroopAction
            | DropHeroAction
            | DropSiegeAction
            | DropSpellAction
            | DelayAction
            | UseAbilityAction
        ],
    ) -> Iterable[str]:
        for action in actions:
            if isinstance(action, DropTroopAction | DropSpellAction):
                if isinstance(action, DropTroopAction):
                    yield action.troop_name
                else:
                    yield action.spell_name
            elif isinstance(action, DropHeroAction):
                if action.hero_name != "all":
                    yield action.hero_name
            elif isinstance(action, DropSiegeAction):
                if action.siege_name != "all":
                    yield action.siege_name
            elif isinstance(action, UseAbilityAction):
                names = action.hero_names or [action.hero_name]
                yield from (name for name in names if name != "all")

    @staticmethod
    def _resolve_directory(path: Path, name: str) -> Path:
        try:
            resolved = path.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"Invalid {name}: {path}") from error
        if not resolved.is_dir():
            raise ValueError(f"Invalid {name}: {path}")
        return resolved

    @staticmethod
    def _load_json(path: Path, name: str) -> object:
        try:
            if path.is_symlink():
                raise ValueError
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"Invalid {name}: {path}") from error
