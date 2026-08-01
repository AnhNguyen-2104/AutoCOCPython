from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

REQUIRED_TEMPLATES: Mapping[str, str] = MappingProxyType(
    {
        "home_attack": "attack_button.png",
        "match_find": "find_match.png",
        "match_find_disabled": "find_match_n.png",
        "opponent_next": "next_button.png",
        "battle_end": "end_battle.png",
        "battle_surrender": "surrender.png",
        "result_return": "return_home.png",
        "army_title": "main_army_title.png",
        "army_attack": "main_army_attack.png",
    }
)
_HERO_TEMPLATE_FILENAMES = (
    "q.png",
    "qg.png",
    "k.png",
    "r.png",
    "dragon_duke.png",
    "ht.png",
)
_SIEGE_TEMPLATE_FILENAMES = (
    "wall_wrecker.png",
    "battle_bimp.png",
    "stone_slammer.png",
    "siege_barracks.png",
    "log_launcher.png",
    "flame_flinger.png",
    "battle_drill.png",
    "troop_launcher.png",
    "sky_wagon.png",
)
RESULT_RESOURCE_TEMPLATES: Mapping[str, str] = MappingProxyType(
    {
        "gold": "icon_gold.png",
        "elixir": "icon_elixir.png",
        "dark_elixir": "icon_de.png",
    }
)
SPELL_TEMPLATE_FILENAMES = (
    "totem.png", "bang.png", "no.png", "dongdat.png", "hoisinh.png",
    "frost_spell.png", "healing_spell.png", "lightning_spell.png",
    "earthquake_spell.png", "haste_spell.png", "clone_spell.png",
    "invis_spell.png", "poison_spell.png", "bat_spell.png",
    "skeleton_spell.png", "jump_spell.png", "overgrownth_spell.png",
)


class MainVillageAssetRegistry:
    """Validate and cache the project-owned templates used for scene detection."""

    def __init__(self, template_root: Path) -> None:
        self._template_root = template_root
        self._templates: Mapping[str, NDArray[np.uint8]] | None = None
        self._deployment_templates: dict[str, NDArray[np.uint8]] = {}
        self._result_resource_templates: Mapping[str, NDArray[np.uint8]] | None = None

    def validate(self) -> Mapping[str, NDArray[np.uint8]]:
        if self._templates is not None:
            return self._templates

        try:
            root = self._template_root.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"Invalid template root: {self._template_root}") from error
        if not root.is_dir():
            raise ValueError(f"Invalid template root: {root}")

        decoded: dict[str, NDArray[np.uint8]] = {}
        for role, filename in REQUIRED_TEMPLATES.items():
            candidate = root / filename
            try:
                if candidate.is_symlink():
                    raise ValueError(f"Template for {role} must not be a symlink")
                resolved = candidate.resolve(strict=True)
                resolved.relative_to(root)
                payload = resolved.read_bytes()
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid template for {role}: {candidate}") from error

            decoded_image = cv2.imdecode(
                np.frombuffer(payload, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if decoded_image is None or decoded_image.size == 0:
                raise ValueError(f"Unreadable template for {role}: {candidate}")
            image = cast(NDArray[np.uint8], decoded_image)
            immutable_image = np.frombuffer(
                image.tobytes(),
                dtype=np.uint8,
            ).reshape(image.shape)
            decoded[role] = immutable_image

        self._templates = MappingProxyType(decoded)
        return self._templates

    def template(self, role: str) -> NDArray[np.uint8]:
        try:
            return self.validate()[role]
        except KeyError as error:
            raise KeyError(f"Unknown Main Village template role: {role}") from error

    def deployment_template(self, filename: str) -> NDArray[np.uint8]:
        """Return one project-owned battle-bar PNG without accepting paths."""
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".png":
            raise ValueError(f"Invalid deployment template name: {filename}")
        cached = self._deployment_templates.get(filename)
        if cached is not None:
            return cached
        root = self._template_root.resolve(strict=True)
        candidate = root / filename
        try:
            if candidate.is_symlink():
                raise ValueError
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
            payload = resolved.read_bytes()
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid deployment template: {filename}") from error
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or decoded.size == 0:
            raise ValueError(f"Unreadable deployment template: {filename}")
        image = cast(NDArray[np.uint8], decoded)
        immutable = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.shape)
        self._deployment_templates[filename] = immutable
        return immutable

    def result_resource_templates(self) -> Mapping[str, NDArray[np.uint8]]:
        if self._result_resource_templates is None:
            root = self._template_root.resolve(strict=True)
            decoded: dict[str, NDArray[np.uint8]] = {}
            for role, filename in RESULT_RESOURCE_TEMPLATES.items():
                candidate = root / filename
                try:
                    if candidate.is_symlink():
                        raise ValueError
                    resolved = candidate.resolve(strict=True)
                    resolved.relative_to(root)
                    payload = resolved.read_bytes()
                except (OSError, ValueError) as error:
                    raise ValueError(
                        f"Invalid result resource template: {filename}"
                    ) from error
                image = cv2.imdecode(
                    np.frombuffer(payload, dtype=np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )
                if (
                    image is None
                    or image.size == 0
                    or image.ndim != 3
                    or image.shape[2] != 4
                ):
                    raise ValueError(
                        f"Unreadable result resource template: {filename}"
                    )
                immutable = np.frombuffer(
                    image.tobytes(),
                    dtype=np.uint8,
                ).reshape(image.shape)
                decoded[role] = immutable
            self._result_resource_templates = MappingProxyType(decoded)
        return self._result_resource_templates

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {
            filename: self.deployment_template(filename)
            for filename in _HERO_TEMPLATE_FILENAMES
        }

    def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {
            filename: self.deployment_template(filename)
            for filename in _SIEGE_TEMPLATE_FILENAMES
        }

    def deployment_spell_templates(self) -> dict[str, NDArray[np.uint8]]:
        return {
            name: self.deployment_template(name) for name in SPELL_TEMPLATE_FILENAMES
        }
