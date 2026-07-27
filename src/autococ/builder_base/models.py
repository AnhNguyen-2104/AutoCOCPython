from dataclasses import dataclass
from enum import StrEnum

from autococ.vision.geometry import Point


class BuilderScene(StrEnum):
    HOME = "home"
    MATCH_MENU = "match_menu"
    STAGE1_PREP = "stage1_prep"
    BATTLE = "battle"
    STAGE2_BATTLE = "stage2_battle"
    RESULT = "result"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Viewport:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class BuilderObservation:
    scene: BuilderScene
    confidence: float
    viewport: Viewport
    attack_center: Point | None = None
    find_center: Point | None = None
    end_center: Point | None = None
    return_center: Point | None = None
    ability_center: Point | None = None
    deployable_cards: tuple[Point, ...] = ()
    damage_percent: int | None = None
    damage_confidence: float = 0.0

    def all_centers(self) -> tuple[Point, ...]:
        optional = (
            self.attack_center,
            self.find_center,
            self.end_center,
            self.return_center,
            self.ability_center,
        )
        return tuple(center for center in optional if center is not None) + self.deployable_cards
