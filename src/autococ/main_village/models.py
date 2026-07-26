from dataclasses import dataclass
from enum import StrEnum


class MainScene(StrEnum):
    HOME = "home"
    MATCH_MENU = "match_menu"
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
class Viewport:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MainObservation:
    scene_observation: SceneObservation
    resources: OpponentResources
    viewport: Viewport

    @property
    def scene(self) -> MainScene:
        return self.scene_observation.scene

    @property
    def scene_confidence(self) -> float:
        return self.scene_observation.confidence
