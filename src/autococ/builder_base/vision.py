from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.models import BuilderObservation, BuilderScene, Viewport
from autococ.vision.geometry import Point, Rect
from autococ.vision.templates import Detection, TemplateMatcher

SCENE_THRESHOLD = 0.90
CARD_THRESHOLD = 0.85
DAMAGE_THRESHOLD = 0.90
ATTACK_DAMAGE_RECT = Rect(1320, 600, 1600, 720)
MAX_DAMAGE_DIGIT_GAP = 6
MAX_DAMAGE_DIGITS = 3
MAX_DAMAGE_BASELINE_DELTA = 4
MIN_DAMAGE_VERTICAL_OVERLAP = 0.80
_NMS_IOU_THRESHOLD = 0.30
_REFERENCE_WIDTH = 1600
_REFERENCE_HEIGHT = 900


@dataclass(frozen=True, slots=True)
class _DamageDigit:
    value: int
    score: float
    bounds: Rect


class BuilderDamageReader:
    def __init__(
        self,
        assets: BuilderBaseAssetRegistry,
        *,
        matcher: TemplateMatcher | None = None,
    ) -> None:
        self._matcher = matcher or TemplateMatcher()
        self._percent = assets.attack_digits["percent"]
        self._digits = {
            digit: template
            for digit, template in assets.attack_digits.items()
            if isinstance(digit, int)
        }

    def read(self, frame: NDArray[np.uint8]) -> tuple[int, float] | None:
        roi = self._damage_roi(frame)
        if roi is None:
            return None
        percent = self._matcher.find_best(roi, self._percent, threshold=DAMAGE_THRESHOLD)
        if percent is None:
            return None
        digits = self._ordered_digits_left_of_percent(roi, percent)
        if not digits:
            return None
        value = int("".join(str(digit.value) for digit in digits))
        confidence = min(percent.score, *(digit.score for digit in digits))
        return (value, confidence) if 0 <= value <= 200 else None

    @staticmethod
    def _damage_roi(frame: NDArray[np.uint8]) -> NDArray[np.uint8] | None:
        if frame.ndim != 3 or frame.shape[2] != 3:
            return None
        if frame.shape[0] < ATTACK_DAMAGE_RECT.bottom or frame.shape[1] < ATTACK_DAMAGE_RECT.right:
            return None
        return frame[
            ATTACK_DAMAGE_RECT.top : ATTACK_DAMAGE_RECT.bottom,
            ATTACK_DAMAGE_RECT.left : ATTACK_DAMAGE_RECT.right,
        ]

    def _ordered_digits_left_of_percent(
        self,
        roi: NDArray[np.uint8],
        percent: Detection,
    ) -> tuple[_DamageDigit, ...]:
        candidates: list[_DamageDigit] = []
        for value, template in self._digits.items():
            if template.shape[0] > roi.shape[0] or template.shape[1] > roi.shape[1]:
                continue
            scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(scores >= DAMAGE_THRESHOLD)
            for x, y in zip(xs, ys, strict=True):
                left, top = int(x), int(y)
                bounds = Rect(
                    left,
                    top,
                    left + int(template.shape[1]),
                    top + int(template.shape[0]),
                )
                if bounds.right > percent.bounds.left:
                    continue
                candidates.append(
                    _DamageDigit(value, float(scores[y, x]), bounds)
                )
        selected: list[_DamageDigit] = []
        for candidate in sorted(candidates, key=lambda digit: digit.score, reverse=True):
            if all(
                _intersection_over_union(candidate.bounds, other.bounds)
                <= _NMS_IOU_THRESHOLD
                for other in selected
            ):
                selected.append(candidate)
        return self._adjacent_digit_run(selected, percent)

    @staticmethod
    def _adjacent_digit_run(
        digits: list[_DamageDigit],
        percent: Detection,
    ) -> tuple[_DamageDigit, ...]:
        run: list[_DamageDigit] = []
        right_edge = percent.bounds.left
        for digit in sorted(digits, key=lambda item: item.bounds.left, reverse=True):
            gap = right_edge - digit.bounds.right
            if gap > MAX_DAMAGE_DIGIT_GAP:
                break
            if gap < -MAX_DAMAGE_DIGIT_GAP:
                return ()
            if not _shares_damage_baseline(digit.bounds, percent.bounds):
                if not run:
                    return ()
                break
            if run and not _shares_damage_baseline(digit.bounds, run[-1].bounds):
                break
            run.append(digit)
            right_edge = digit.bounds.left
        if not run or len(run) > MAX_DAMAGE_DIGITS:
            return ()
        return tuple(reversed(run))


def _intersection_over_union(first: Rect, second: Rect) -> float:
    overlap_width = max(0, min(first.right, second.right) - max(first.left, second.left))
    overlap_height = max(0, min(first.bottom, second.bottom) - max(first.top, second.top))
    intersection = overlap_width * overlap_height
    first_area = (first.right - first.left) * (first.bottom - first.top)
    second_area = (second.right - second.left) * (second.bottom - second.top)
    return intersection / (first_area + second_area - intersection)


def _shares_damage_baseline(first: Rect, second: Rect) -> bool:
    overlap = max(0, min(first.bottom, second.bottom) - max(first.top, second.top))
    shortest_height = min(first.bottom - first.top, second.bottom - second.top)
    return (
        shortest_height > 0
        and overlap / shortest_height >= MIN_DAMAGE_VERTICAL_OVERLAP
        and abs(first.bottom - second.bottom) <= MAX_DAMAGE_BASELINE_DELTA
    )


class BuilderBaseVision:
    def __init__(
        self,
        assets: BuilderBaseAssetRegistry,
        *,
        matcher: TemplateMatcher | None = None,
        damage_reader: BuilderDamageReader | None = None,
    ) -> None:
        self._assets = assets
        self._matcher = matcher or TemplateMatcher()
        self._damage_reader = damage_reader or BuilderDamageReader(assets, matcher=self._matcher)

    def observe(self, frame: NDArray[np.uint8]) -> BuilderObservation:
        self._validate_frame(frame)
        viewport = Viewport(width=int(frame.shape[1]), height=int(frame.shape[0]))
        result = self._find(frame, "result_return")
        if result is not None:
            return BuilderObservation(
                BuilderScene.RESULT,
                result.score,
                viewport,
                return_center=result.center,
            )

        find = self._find(frame, "menu_find")
        if find is not None:
            return BuilderObservation(
                BuilderScene.MATCH_MENU,
                find.score,
                viewport,
                find_center=find.center,
            )

        attack = self._find(frame, "home_attack")
        if attack is not None:
            return BuilderObservation(
                BuilderScene.HOME,
                attack.score,
                viewport,
                attack_center=attack.center,
            )

        machine = self._non_active_machine(frame)
        cards = self._card_centers(frame)
        if machine is not None and cards:
            return BuilderObservation(
                BuilderScene.STAGE1_PREP,
                machine.score,
                viewport,
                deployable_cards=cards,
            )

        end = self._find(frame, "battle_end")
        if end is not None:
            damage = self._damage_reader.read(frame)
            ability = self._active_machine_center(frame)
            if damage is not None and damage[0] >= 100 and damage[1] >= DAMAGE_THRESHOLD:
                return BuilderObservation(
                    BuilderScene.STAGE2_BATTLE,
                    min(end.score, damage[1]),
                    viewport,
                    end_center=end.center,
                    ability_center=ability,
                    damage_percent=damage[0],
                    damage_confidence=damage[1],
                )
            return BuilderObservation(
                BuilderScene.BATTLE,
                end.score,
                viewport,
                end_center=end.center,
                ability_center=ability,
                damage_percent=damage[0] if damage is not None else None,
                damage_confidence=damage[1] if damage is not None else 0.0,
            )

        return BuilderObservation(BuilderScene.UNKNOWN, 0.0, viewport)

    @staticmethod
    def _validate_frame(frame: NDArray[np.uint8]) -> None:
        if (
            frame.ndim != 3
            or frame.shape != (_REFERENCE_HEIGHT, _REFERENCE_WIDTH, 3)
            or frame.size == 0
            or frame.dtype != np.uint8
        ):
            raise ValueError("Builder Base frame must be a 1600x900 uint8 BGR image")

    def _find(
        self,
        frame: NDArray[np.uint8],
        role: str,
        *,
        threshold: float = SCENE_THRESHOLD,
    ) -> Detection | None:
        template = self._assets.template(role)
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return None
        return self._matcher.find_best(frame, template, threshold=threshold)

    def _non_active_machine(self, frame: NDArray[np.uint8]) -> Detection | None:
        matches = (
            self._find(frame, "battle_copter"),
            self._find(frame, "battle_machine"),
        )
        return max(
            (match for match in matches if match is not None),
            key=lambda match: match.score,
            default=None,
        )

    def _card_centers(self, frame: NDArray[np.uint8]) -> tuple[Point, ...]:
        matches = (
            self._find(frame, role, threshold=CARD_THRESHOLD)
            for role in self._assets.card_arrows
        )
        return tuple(match.center for match in matches if match is not None)

    def _active_machine_center(self, frame: NDArray[np.uint8]) -> Point | None:
        copters = self._find_all(frame, "battle_copter_active")
        machines = self._find_all(frame, "battle_machine_active")
        if copters and machines:
            return None
        active = sorted(
            copters or machines,
            key=lambda match: match.score,
            reverse=True,
        )
        if not active:
            return None
        if len(active) > 1 and active[0].score - active[1].score <= 0.05:
            return None
        return active[0].center

    def _find_all(self, frame: NDArray[np.uint8], role: str) -> tuple[Detection, ...]:
        template = self._assets.template(role)
        if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
            return ()
        scores = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(scores >= SCENE_THRESHOLD)
        candidates = [
            Detection(
                score=float(scores[y, x]),
                center=Point(int(x) + template.shape[1] // 2, int(y) + template.shape[0] // 2),
                bounds=Rect(
                    int(x),
                    int(y),
                    int(x) + template.shape[1],
                    int(y) + template.shape[0],
                ),
            )
            for x, y in zip(xs, ys, strict=True)
        ]
        selected: list[Detection] = []
        for candidate in sorted(candidates, key=lambda detection: detection.score, reverse=True):
            if all(
                _intersection_over_union(candidate.bounds, other.bounds)
                <= _NMS_IOU_THRESHOLD
                for other in selected
            ):
                selected.append(candidate)
        return tuple(selected)
