from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from autococ.vision.geometry import Point, Rect


@dataclass(frozen=True, slots=True)
class Detection:
    score: float
    center: Point
    bounds: Rect


class TemplateMatcher:
    def find_best(
        self,
        scene: NDArray[np.uint8],
        template: NDArray[np.uint8],
        *,
        threshold: float,
    ) -> Detection | None:
        if scene.ndim != template.ndim or scene.shape[2:] != template.shape[2:]:
            raise ValueError("Scene and template must have the same dimensions")
        if np.ptp(template) == 0:
            return None

        result = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score < threshold:
            return None
        width = int(template.shape[1])
        height = int(template.shape[0])
        left, top = location
        return Detection(
            score=float(score),
            center=Point(left + width // 2, top + height // 2),
            bounds=Rect(left, top, left + width, top + height),
        )
