"""Fail-closed Main Village observation primitives."""

from autococ.main_village.assets import (
    REQUIRED_TEMPLATES,
    MainVillageAssetRegistry,
)
from autococ.main_village.engine import MainVillageEngine, SafetyStop
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.policy import meets_resource_thresholds
from autococ.main_village.port import MainVillageDevicePort
from autococ.main_village.vision import MainVillageVision, ResourceDigitReader

__all__ = [
    "REQUIRED_TEMPLATES",
    "MainObservation",
    "MainVillageDevicePort",
    "MainVillageEngine",
    "MainScene",
    "MainVillageAssetRegistry",
    "MainVillageVision",
    "OpponentResources",
    "ResourceDigitReader",
    "SceneObservation",
    "SafetyStop",
    "Viewport",
    "meets_resource_thresholds",
]
