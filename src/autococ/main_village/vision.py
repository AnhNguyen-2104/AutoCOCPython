import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.main_village.assets import MainVillageAssetRegistry
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    SceneObservation,
    Viewport,
)
from autococ.vision.geometry import Point, Rect, ScreenGeometry
from autococ.vision.templates import Detection, TemplateMatcher

REFERENCE_WIDTH = 1600
REFERENCE_HEIGHT = 900
GOLD_RECT = Rect(35, 105, 235, 165)
ELIXIR_RECT = Rect(35, 165, 235, 220)
DARK_RECT = Rect(35, 220, 235, 275)
_RESOURCE_RECTS = (GOLD_RECT, ELIXIR_RECT, DARK_RECT)
_NORMALIZED_GLYPH_SIZE = 32
_NORMALIZED_GLYPH_CONTENT = 26
_MIN_AMBIGUITY_MARGIN = 0.08


class ResourceDigitReader:
    def __init__(self, digit_root: Path, *, min_confidence: float = 0.85) -> None:
        if not math.isfinite(min_confidence) or not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be finite and between 0.0 and 1.0")
        self._min_confidence = min_confidence
        self._templates = self._load_templates(digit_root)
        self._geometry = ScreenGeometry(REFERENCE_WIDTH, REFERENCE_HEIGHT)

    def read(self, frame: NDArray[np.uint8]) -> OpponentResources:
        height, width = frame.shape[:2]
        readings: list[int] = []
        all_scores: list[float] = []
        for reference_rect in _RESOURCE_RECTS:
            rect = self._geometry.rect_to_device(
                reference_rect,
                width=width,
                height=height,
            )
            reading = self._read_rect(
                frame[rect.top : rect.bottom, rect.left : rect.right],
                width_scale=width / REFERENCE_WIDTH,
                height_scale=height / REFERENCE_HEIGHT,
            )
            if reading is None:
                return OpponentResources.unreadable()
            value, scores = reading
            readings.append(value)
            all_scores.extend(scores)

        confidence = float(np.mean(all_scores)) if all_scores else 0.0
        if confidence < self._min_confidence:
            return OpponentResources.unreadable(confidence=confidence)
        return OpponentResources(
            gold=readings[0],
            elixir=readings[1],
            dark_elixir=readings[2],
            confidence=confidence,
        )

    def _read_rect(
        self,
        roi: NDArray[np.uint8],
        *,
        width_scale: float,
        height_scale: float,
    ) -> tuple[int, list[float]] | None:
        icon_width = max(1, round(40 * width_scale))
        if roi.size == 0 or icon_width >= roi.shape[1]:
            return None
        gray = cv2.cvtColor(roi[:, icon_width:], cv2.COLOR_BGR2GRAY)
        _, raw_mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )
        mask = cast(NDArray[np.uint8], raw_mask)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
        glyphs: list[tuple[int, NDArray[np.uint8]]] = []
        min_width = max(1, round(4 * width_scale))
        max_width = max(min_width, round(22 * width_scale))
        min_height = max(1, round(16 * height_scale))
        max_height = max(min_height, round(30 * height_scale))
        min_area = max(1, round(80 * width_scale * height_scale))
        for label in range(1, count):
            x, y, glyph_width, glyph_height, area = (
                int(value) for value in stats[label]
            )
            if not (
                min_width <= glyph_width <= max_width
                and min_height <= glyph_height <= max_height
                and area >= min_area
            ):
                continue
            component = np.where(
                labels[y : y + glyph_height, x : x + glyph_width] == label,
                255,
                0,
            ).astype(np.uint8)
            glyphs.append((x, self._normalize_mask(component)))

        if not glyphs:
            return None

        digits: list[str] = []
        scores: list[float] = []
        for _, glyph in sorted(glyphs, key=lambda item: item[0]):
            ranked = sorted(
                (
                    (
                        digit,
                        float(
                            cv2.matchTemplate(
                                glyph,
                                template,
                                cv2.TM_CCOEFF_NORMED,
                            )[0, 0]
                        ),
                    )
                    for digit, template in self._templates.items()
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            best_digit, best_score = ranked[0]
            if best_score - ranked[1][1] < _MIN_AMBIGUITY_MARGIN:
                return None
            digits.append(str(best_digit))
            scores.append(best_score)
        return int("".join(digits)), scores

    @staticmethod
    def _load_templates(digit_root: Path) -> Mapping[int, NDArray[np.uint8]]:
        try:
            root = digit_root.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"Invalid digit template root: {digit_root}") from error
        if not root.is_dir():
            raise ValueError(f"Invalid digit template root: {root}")

        templates: dict[int, NDArray[np.uint8]] = {}
        for digit in range(10):
            candidate = root / f"{digit}.png"
            try:
                if candidate.is_symlink():
                    raise ValueError("Digit templates must not be symlinks")
                resolved = candidate.resolve(strict=True)
                resolved.relative_to(root)
                payload = resolved.read_bytes()
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid digit template: {candidate}") from error
            image = cv2.imdecode(
                np.frombuffer(payload, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(f"Unreadable digit template: {candidate}")
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
            mask = np.where(
                (gray > 100) & (image[:, :, 3] > 0),
                255,
                0,
            ).astype(np.uint8)
            normalized = ResourceDigitReader._normalize_mask(mask)
            immutable_template = np.frombuffer(
                normalized.tobytes(),
                dtype=np.uint8,
            ).reshape(normalized.shape)
            templates[digit] = immutable_template
        return MappingProxyType(templates)

    @staticmethod
    def _normalize_mask(mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
        points = cv2.findNonZero(mask)
        if points is None:
            raise ValueError("Digit glyph must contain foreground pixels")
        x, y, width, height = cv2.boundingRect(points)
        tight = mask[y : y + height, x : x + width]
        scale = min(
            _NORMALIZED_GLYPH_CONTENT / width,
            _NORMALIZED_GLYPH_CONTENT / height,
        )
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = cv2.resize(
            tight,
            (resized_width, resized_height),
            interpolation=cv2.INTER_NEAREST,
        )
        normalized = np.zeros(
            (_NORMALIZED_GLYPH_SIZE, _NORMALIZED_GLYPH_SIZE),
            dtype=np.uint8,
        )
        left = (_NORMALIZED_GLYPH_SIZE - resized_width) // 2
        top = (_NORMALIZED_GLYPH_SIZE - resized_height) // 2
        normalized[top : top + resized_height, left : left + resized_width] = resized
        return normalized


class MainVillageVision:
    def __init__(
        self,
        assets: MainVillageAssetRegistry,
        *,
        resource_reader: ResourceDigitReader,
        threshold: float = 0.85,
        matcher: TemplateMatcher | None = None,
    ) -> None:
        self._templates = assets.validate()
        self._resource_reader = resource_reader
        self._threshold = threshold
        self._matcher = matcher or TemplateMatcher()

    def observe(self, png: bytes) -> MainObservation:
        decoded_frame = cv2.imdecode(
            np.frombuffer(png, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if decoded_frame is None or decoded_frame.size == 0:
            raise ValueError("Screenshot must be a decodable non-empty PNG")
        frame = cast(NDArray[np.uint8], decoded_frame)
        height, width = frame.shape[:2]
        viewport = Viewport(width=width, height=height)
        scene, action_centers, find_match_available, find_match_disabled = (
            self._observe_scene(frame)
        )
        resources = (
            self._resource_reader.read(frame)
            if scene.scene is MainScene.OPPONENT
            else OpponentResources.unreadable()
        )
        return MainObservation(
            scene_observation=scene,
            resources=resources,
            viewport=viewport,
            action_centers=MappingProxyType(action_centers),
            find_match_available=find_match_available,
            find_match_disabled=find_match_disabled,
        )

    def _observe_scene(
        self,
        frame: NDArray[np.uint8],
    ) -> tuple[SceneObservation, dict[str, Point], bool, bool]:
        height, width = frame.shape[:2]
        lower_left_top = round(height * 0.65)
        right_left = round(width * 0.65)
        lower_half_top = round(height * 0.5)
        lower_left = frame[lower_left_top:, : round(width * 0.35)]
        right = frame[:, right_left:]
        lower_half = frame[lower_half_top:, :]

        result = self._find(lower_half, "result_return", width=width, height=height)
        if result is not None:
            return (
                SceneObservation(MainScene.RESULT, result.score),
                {"result_return": self._offset_center(result.center, top=lower_half_top)},
                False,
                False,
            )

        next_button = self._find(right, "opponent_next", width=width, height=height)
        end_battle = self._find(
            lower_left,
            "battle_end",
            width=width,
            height=height,
        )
        if next_button is not None and end_battle is not None:
            return (
                SceneObservation(
                    MainScene.OPPONENT,
                    min(next_button.score, end_battle.score),
                ),
                {"opponent_next": self._offset_center(next_button.center, left=right_left)},
                False,
                False,
            )
        if end_battle is not None:
            return SceneObservation(MainScene.BATTLE, end_battle.score), {}, False, False

        army_title_region = frame[: round(height * 0.25), : round(width * 0.45)]
        army_attack_top = round(height * 0.65)
        army_attack_left = round(width * 0.60)
        army_attack_region = frame[army_attack_top:, army_attack_left:]
        army_title = self._find(
            army_title_region,
            "army_title",
            width=width,
            height=height,
        )
        army_attack = self._find(
            army_attack_region,
            "army_attack",
            width=width,
            height=height,
        )
        if army_title is not None and army_attack is not None:
            return (
                SceneObservation(
                    MainScene.ARMY_REVIEW,
                    min(army_title.score, army_attack.score),
                ),
                {
                    "army_attack": self._offset_center(
                        army_attack.center,
                        left=army_attack_left,
                        top=army_attack_top,
                    )
                },
                False,
                False,
            )

        find_match = self._find(frame, "match_find", width=width, height=height)
        find_disabled = self._find(
            frame,
            "match_find_disabled",
            width=width,
            height=height,
        )
        match_detection = find_match or find_disabled
        if match_detection is not None:
            return (
                SceneObservation(MainScene.MATCH_MENU, match_detection.score),
                {"match_find": find_match.center} if find_match is not None else {},
                find_match is not None,
                find_match is None and find_disabled is not None,
            )

        attack = self._find(lower_left, "home_attack", width=width, height=height)
        if attack is not None:
            return (
                SceneObservation(MainScene.HOME, attack.score),
                {"home_attack": self._offset_center(attack.center, top=lower_left_top)},
                False,
                False,
            )
        return SceneObservation(MainScene.UNKNOWN, 0.0), {}, False, False

    @staticmethod
    def _offset_center(point: Point, *, left: int = 0, top: int = 0) -> Point:
        return Point(point.x + left, point.y + top)

    def _find(
        self,
        frame: NDArray[np.uint8],
        role: str,
        *,
        width: int,
        height: int,
    ) -> Detection | None:
        template = self._templates[role]
        scaled_width = max(1, round(template.shape[1] * width / REFERENCE_WIDTH))
        scaled_height = max(1, round(template.shape[0] * height / REFERENCE_HEIGHT))
        if (scaled_width, scaled_height) != (template.shape[1], template.shape[0]):
            template = cast(
                NDArray[np.uint8],
                cv2.resize(
                    template,
                    (scaled_width, scaled_height),
                    interpolation=cv2.INTER_AREA,
                ),
            )
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return None
        return self._matcher.find_best(frame, template, threshold=self._threshold)
