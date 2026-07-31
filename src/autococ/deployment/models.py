"""Strict, reference-viewport deployment program schemas."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import PurePath
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

REFERENCE_WIDTH = 1600
REFERENCE_HEIGHT = 900


class Direction(StrEnum):
    TOP_RIGHT = "top_right"
    TOP_LEFT = "top_left"
    BOTTOM_RIGHT = "bottom_right"
    BOTTOM_LEFT = "bottom_left"


type CoordinateReference = Literal["@troops", "@balloons", "@heroes", "@rage", "@freeze", "@custom"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_template_name(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError("template name must not be blank or padded")
    path = PurePath(value)
    if path.name != value or path.suffix.lower() != ".png":
        raise ValueError("template name must be a single .png filename")
    return value


class _PointAction(_StrictModel):
    coords: CoordinateReference
    custom_points: tuple[tuple[StrictInt, StrictInt], ...] | None = None

    @field_validator("custom_points")
    @classmethod
    def validate_custom_points(
        cls, value: tuple[tuple[StrictInt, StrictInt], ...] | None
    ) -> tuple[tuple[StrictInt, StrictInt], ...] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("custom_points must not be empty")
        for point in value:
            if len(point) != 2:
                raise ValueError("each custom point must contain exactly x and y")
            x, y = point
            if not 0 <= x < REFERENCE_WIDTH or not 0 <= y < REFERENCE_HEIGHT:
                raise ValueError("custom point is outside the 1600x900 reference viewport")
        return value

    @model_validator(mode="after")
    def validate_coordinate_source(self) -> _PointAction:
        if self.coords == "@custom" and self.custom_points is None:
            raise ValueError("@custom coordinates require custom_points")
        if self.coords != "@custom" and self.custom_points is not None:
            raise ValueError("custom_points are only allowed with @custom coordinates")
        return self


class DropTroopAction(_PointAction):
    type: Literal["drop_troop"]
    troop_name: str
    count: StrictInt

    @field_validator("troop_name")
    @classmethod
    def validate_troop_name(cls, value: str) -> str:
        return _validate_template_name(value)

    @field_validator("count")
    @classmethod
    def validate_count(cls, value: StrictInt) -> StrictInt:
        if value != -1 and not 1 <= value <= 100:
            raise ValueError("count must be -1 or between 1 and 100")
        return value


class DropHeroAction(_PointAction):
    type: Literal["drop_hero"]
    hero_name: str

    @field_validator("hero_name")
    @classmethod
    def validate_hero_name(cls, value: str) -> str:
        return value if value == "all" else _validate_template_name(value)


class DropSiegeAction(_PointAction):
    type: Literal["drop_siege"]
    siege_name: str

    @field_validator("siege_name")
    @classmethod
    def validate_siege_name(cls, value: str) -> str:
        return value if value == "all" else _validate_template_name(value)


class DropSpellAction(_PointAction):
    type: Literal["drop_spell"]
    spell_name: str

    @field_validator("spell_name")
    @classmethod
    def validate_spell_name(cls, value: str) -> str:
        return value if value == "all" else _validate_template_name(value)


class DelayAction(_StrictModel):
    type: Literal["delay"]
    time_ms: Annotated[StrictInt, Field(ge=0, le=30_000)]


class UseAbilityAction(_StrictModel):
    type: Literal["use_ability"]
    hero_name: str
    hero_names: tuple[str, ...] | None = None

    @field_validator("hero_name")
    @classmethod
    def validate_ability_hero_name(cls, value: str) -> str:
        return value if value == "all" else _validate_template_name(value)

    @field_validator("hero_names")
    @classmethod
    def validate_ability_hero_names(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("hero_names must not be empty")
        return tuple(name if name == "all" else _validate_template_name(name) for name in value)


type DeploymentAction = Annotated[
    DropTroopAction
    | DropHeroAction
    | DropSiegeAction
    | DropSpellAction
    | DelayAction
    | UseAbilityAction,
    Field(discriminator="type"),
]


class DeploymentProgram(_StrictModel):
    name: str = "unnamed"
    coordinate_sets: Mapping[CoordinateReference, tuple[tuple[StrictInt, StrictInt], ...]] = (
        Field(default_factory=lambda: MappingProxyType({}), validate_default=True)
    )
    actions: Annotated[tuple[DeploymentAction, ...], Field(max_length=200)]

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("program name must not be blank")
        return value

    @field_validator("coordinate_sets")
    @classmethod
    def validate_coordinate_sets(
        cls, value: Mapping[CoordinateReference, tuple[tuple[StrictInt, StrictInt], ...]]
    ) -> Mapping[CoordinateReference, tuple[tuple[StrictInt, StrictInt], ...]]:
        frozen: dict[CoordinateReference, tuple[tuple[StrictInt, StrictInt], ...]] = {}
        for reference, points in value.items():
            if reference == "@custom":
                raise ValueError("@custom points belong on individual actions")
            _PointAction(coords="@custom", custom_points=points)
            frozen[reference] = points
        return MappingProxyType(frozen)
