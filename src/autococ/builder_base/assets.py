from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

TEMPLATE_FILENAMES: Mapping[str, str] = MappingProxyType(
    {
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
)
ATTACK_DIGIT_FILENAMES: Mapping[int | str, str] = MappingProxyType(
    {
        **{digit: f"digits/attack/{digit}.png" for digit in range(10)},
        "percent": "digits/attack/pt.png",
    }
)
CARD_ARROW_FILENAMES: Mapping[str, str] = MappingProxyType(
    {"switch_machine": "switch_machine.png"}
)
_SCENE_ROLES = (
    "home_attack",
    "menu_attack",
    "menu_find",
    "battle_end",
    "result_return",
)
_MACHINE_ROLES = ("battle_copter", "battle_machine")
_ACTIVE_MACHINE_ROLES = ("battle_copter_active", "battle_machine_active")


class BuilderBaseAssetRegistry:
    """Strict, immutable access to project-owned Builder Base vision templates."""

    def __init__(self, template_root: Path) -> None:
        self._template_root = template_root
        self._templates: Mapping[str, NDArray[np.uint8]] | None = None
        self._attack_digits: Mapping[int | str, NDArray[np.uint8]] | None = None
        self._card_arrows: Mapping[str, NDArray[np.uint8]] | None = None

    def validate(self) -> Mapping[str, NDArray[np.uint8]]:
        self._load_all()
        assert self._templates is not None
        return self._templates

    @property
    def scene_templates(self) -> Mapping[str, NDArray[np.uint8]]:
        templates = self.validate()
        return MappingProxyType({role: templates[role] for role in _SCENE_ROLES})

    @property
    def attack_digits(self) -> Mapping[int | str, NDArray[np.uint8]]:
        self._load_all()
        assert self._attack_digits is not None
        return self._attack_digits

    @property
    def card_arrows(self) -> Mapping[str, NDArray[np.uint8]]:
        self._load_all()
        assert self._card_arrows is not None
        return self._card_arrows

    @property
    def machines(self) -> Mapping[str, NDArray[np.uint8]]:
        templates = self.validate()
        return MappingProxyType({role: templates[role] for role in _MACHINE_ROLES})

    @property
    def active_machines(self) -> Mapping[str, NDArray[np.uint8]]:
        templates = self.validate()
        return MappingProxyType(
            {role: templates[role] for role in _ACTIVE_MACHINE_ROLES}
        )

    def template(self, role: str) -> NDArray[np.uint8]:
        templates = self.validate()
        if role in templates:
            return templates[role]
        arrows = self.card_arrows
        if role in arrows:
            return arrows[role]
        raise KeyError(f"Unknown Builder Base template role: {role}")

    def _load_all(self) -> None:
        if self._templates is not None:
            return
        root = self._resolve_root()
        templates = {
            role: self._load_image(root, role, filename)
            for role, filename in TEMPLATE_FILENAMES.items()
        }
        attack_digits = {
            digit: self._load_image(root, str(digit), filename)
            for digit, filename in ATTACK_DIGIT_FILENAMES.items()
        }
        card_arrows = {
            role: self._load_image(root, role, filename)
            for role, filename in CARD_ARROW_FILENAMES.items()
        }
        self._templates = MappingProxyType(templates)
        self._attack_digits = MappingProxyType(attack_digits)
        self._card_arrows = MappingProxyType(card_arrows)

    def _resolve_root(self) -> Path:
        try:
            root = self._template_root.resolve(strict=True)
        except OSError as error:
            raise ValueError(
                f"Invalid Builder Base template root: {self._template_root}"
            ) from error
        if not root.is_dir():
            raise ValueError(f"Invalid Builder Base template root: {root}")
        return root

    @staticmethod
    def _load_image(root: Path, role: str, filename: str) -> NDArray[np.uint8]:
        candidate = root / filename
        try:
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
            payload = resolved.read_bytes()
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid Builder Base template for {role}: {candidate}") from error
        if not payload:
            raise ValueError(f"Invalid Builder Base template for {role}: {candidate}")
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            raise ValueError(f"Unreadable Builder Base template for {role}: {candidate}")
        image = cast(NDArray[np.uint8], decoded)
        return np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.shape)
