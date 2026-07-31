import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from autococ.vision.geometry import Point

RESULT_RESOURCE_MIN_CONFIDENCE = 0.85


class MainScene(StrEnum):
    HOME = "home"
    MATCH_MENU = "match_menu"
    ARMY_REVIEW = "army_review"
    OPPONENT = "opponent"
    BATTLE = "battle"
    RESULT = "result"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class SceneObservation:
    scene: MainScene
    confidence: float


@dataclass(frozen=True, slots=True)
class OpponentResources:
    gold: int | None
    elixir: int | None
    dark_elixir: int | None
    confidence: float

    @classmethod
    def unreadable(cls, *, confidence: float = 0.0) -> "OpponentResources":
        return cls(
            gold=None,
            elixir=None,
            dark_elixir=None,
            confidence=confidence,
        )


@dataclass(frozen=True, slots=True)
class ResultResources:
    gold: int | None
    elixir: int | None
    dark_elixir: int | None
    confidence: float

    @classmethod
    def unreadable(cls, *, confidence: float = 0.0) -> "ResultResources":
        return cls(
            gold=None,
            elixir=None,
            dark_elixir=None,
            confidence=confidence,
        )

    @property
    def is_readable(self) -> bool:
        return (
            self.gold is not None
            and self.gold >= 0
            and self.elixir is not None
            and self.elixir >= 0
            and self.dark_elixir is not None
            and self.dark_elixir >= 0
            and math.isfinite(self.confidence)
            and self.confidence >= RESULT_RESOURCE_MIN_CONFIDENCE
        )


@dataclass(frozen=True, slots=True)
class SessionLoot:
    gold: int = 0
    elixir: int = 0
    dark_elixir: int = 0
    completed_battles: int = 0

    def add(self, result: ResultResources) -> "SessionLoot":
        if not result.is_readable:
            return self
        assert result.gold is not None and result.elixir is not None
        assert result.dark_elixir is not None
        return SessionLoot(
            gold=self.gold + result.gold,
            elixir=self.elixir + result.elixir,
            dark_elixir=self.dark_elixir + result.dark_elixir,
            completed_battles=self.completed_battles + 1,
        )


@dataclass(frozen=True, slots=True)
class Viewport:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MainObservation:
    scene_observation: SceneObservation
    resources: OpponentResources
    viewport: Viewport
    action_centers: Mapping[str, Point] = field(
        default_factory=lambda: MappingProxyType({})
    )
    find_match_available: bool = False
    find_match_disabled: bool = False

    @property
    def scene(self) -> MainScene:
        return self.scene_observation.scene

    @property
    def scene_confidence(self) -> float:
        return self.scene_observation.confidence
