"""Fail-closed Main Village observation primitives."""

from autococ.main_village.assets import (
    REQUIRED_TEMPLATES,
    MainVillageAssetRegistry,
)
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.vision import MainVillageVision, ResourceDigitReader

__all__ = [
    "REQUIRED_TEMPLATES",
    "MainObservation",
    "MainScene",
    "MainVillageAssetRegistry",
    "MainVillageVision",
    "OpponentResources",
    "ResourceDigitReader",
    "SceneObservation",
    "Viewport",
]
