from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from time import monotonic
from typing import Literal, Protocol, cast

import cv2
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray

from autococ.adb.session import DeviceSession
from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.controller import CancellationToken
from autococ.vision.geometry import Point, Rect, ScreenGeometry
from autococ.vision.templates import TemplateMatcher

BATTLEFIELD = Rect(180, 100, 1420, 700)
BUILDER_EXCLUSIONS = (
    Rect(0, 540, 220, 700),
    Rect(180, 540, 520, 700),
    Rect(1420, 0, 1600, 250),
)
CARD_SEARCH = Rect(80, 720, 1300, 900)
MAX_STAGE_DEPLOYMENTS = 12
_REFERENCE_WIDTH = 1600
_REFERENCE_HEIGHT = 900
_STAGE_ONE_MIN_PIXELS = 300
_STAGE_ONE_MARGIN = 30
_STAGE_TWO_INPUT = 1280
_STAGE_TWO_CONFIDENCE = 0.40
_STAGE_TWO_NMS_IOU = 0.50
_STAGE_TWO_MIN_AREA = 2000
_STAGE_TWO_CLEARANCE = 12


class BuilderDeploymentSafetyError(RuntimeError):
    """Raised before unsafe Builder Base input can be dispatched."""


class _ZoneProvider(Protocol):
    def points_for_stage(
        self, frame: NDArray[np.uint8], *, stage: Literal[1, 2]
    ) -> tuple[Point, ...]: ...


class _CardProvider(Protocol):
    def deployable_cards(self, frame: NDArray[np.uint8]) -> tuple[Point, ...]: ...


_StageValidator = Callable[[NDArray[np.uint8], Literal[1, 2]], bool]


def point_in_rect(rect: Rect, point: Point) -> bool:
    return rect.left <= point.x < rect.right and rect.top <= point.y < rect.bottom


def decode_verified_png(payload: bytes) -> NDArray[np.uint8]:
    encoded = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise BuilderDeploymentSafetyError("Unable to decode current Builder Base frame")
    verified = cast(NDArray[np.uint8], frame)
    _validate_frame(verified)
    return verified


class BuilderDeployZoneDetector:
    def __init__(
        self,
        model_path: Path,
        geometry: ScreenGeometry,
        *,
        session_factory: Callable[[str], ort.InferenceSession] = ort.InferenceSession,
    ) -> None:
        self._model_path = model_path
        self._geometry = geometry
        self._session_factory = session_factory
        self._session: ort.InferenceSession | None = None

    def points_for_stage(
        self, frame: NDArray[np.uint8], *, stage: Literal[1, 2]
    ) -> tuple[Point, ...]:
        _validate_frame(frame)
        if stage == 1:
            return self._stage_one_points(frame)
        return self._stage_two_points(frame)

    def _stage_one_points(self, frame: NDArray[np.uint8]) -> tuple[Point, ...]:
        battlefield = self._rect_for(frame, BATTLEFIELD)
        exclusions = self._exclusions_for(frame)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red_low = cast(
            NDArray[np.uint8],
            cv2.inRange(
                hsv,
                np.array((0, 90, 50), dtype=np.uint8),
                np.array((10, 255, 255), dtype=np.uint8),
            ),
        )
        red_high = cast(
            NDArray[np.uint8],
            cv2.inRange(
                hsv,
                np.array((170, 90, 50), dtype=np.uint8),
                np.array((180, 255, 255), dtype=np.uint8),
            ),
        )
        red = cast(NDArray[np.uint8], cv2.bitwise_or(red_low, red_high))
        red[: battlefield.top] = 0
        red[battlefield.bottom :] = 0
        red[:, : battlefield.left] = 0
        red[:, battlefield.right :] = 0
        red_pixels = int(np.count_nonzero(red))
        if red_pixels < _STAGE_ONE_MIN_PIXELS or not _has_three_separated_sides(red):
            raise BuilderDeploymentSafetyError("Stage-one red deployment boundary is not verified")
        exterior, sealed_boundary = _stage_one_exterior(red, battlefield)
        clearance = cast(
            NDArray[np.float32],
            cv2.distanceTransform((sealed_boundary == 0).astype(np.uint8), cv2.DIST_L2, 5),
        )
        valid = exterior & _safe_mask(frame.shape[:2], battlefield, exclusions)
        valid &= clearance >= _scaled(_STAGE_ONE_MARGIN, frame.shape[1], _REFERENCE_WIDTH)
        return _farthest_points(valid, clearance, minimum=2)

    def _stage_two_points(self, frame: NDArray[np.uint8]) -> tuple[Point, ...]:
        input_tensor, scale, pad_x, pad_y = _letterbox_rgb(frame)
        session = self._model_session()
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise BuilderDeploymentSafetyError("Unexpected deploy-zone model input")
        try:
            outputs = session.run(None, {inputs[0].name: input_tensor})
        except Exception as error:
            raise BuilderDeploymentSafetyError("Deploy-zone model execution failed") from error
        valid_mask = _decode_stage_two_outputs(outputs, scale, pad_x, pad_y, frame.shape[:2])
        battlefield = self._rect_for(frame, BATTLEFIELD)
        valid_mask &= _safe_mask(frame.shape[:2], battlefield, self._exclusions_for(frame))
        area = int(np.count_nonzero(valid_mask))
        if area < _scaled_area(_STAGE_TWO_MIN_AREA, frame.shape[1], frame.shape[0]):
            raise BuilderDeploymentSafetyError("Verified deploy-zone mask is too small")
        clearance = cast(
            NDArray[np.float32],
            cv2.distanceTransform(valid_mask.astype(np.uint8), cv2.DIST_L2, 5),
        )
        threshold = _scaled(_STAGE_TWO_CLEARANCE, frame.shape[1], _REFERENCE_WIDTH)
        points = _farthest_points(valid_mask & (clearance >= threshold), clearance, minimum=1)
        if any(not point_in_rect(battlefield, point) for point in points):
            raise BuilderDeploymentSafetyError("Verified deploy-zone point is unsafe")
        return points

    def _model_session(self) -> ort.InferenceSession:
        if self._session is None:
            try:
                if not self._model_path.is_file():
                    raise ValueError
                self._session = self._session_factory(str(self._model_path))
            except (OSError, ValueError, ort.OrtRuntimeError) as error:
                raise BuilderDeploymentSafetyError("Unable to load deploy-zone model") from error
        return self._session

    def _rect_for(self, frame: NDArray[np.uint8], rect: Rect) -> Rect:
        return self._geometry.rect_to_device(rect, width=frame.shape[1], height=frame.shape[0])

    def _exclusions_for(self, frame: NDArray[np.uint8]) -> tuple[Rect, ...]:
        return tuple(self._rect_for(frame, exclusion) for exclusion in BUILDER_EXCLUSIONS)


class BuilderCardScanner:
    def __init__(
        self,
        assets: BuilderBaseAssetRegistry,
        matcher: TemplateMatcher,
        geometry: ScreenGeometry,
    ) -> None:
        self._assets = assets
        self._matcher = matcher
        self._geometry = geometry

    def deployable_cards(self, frame: NDArray[np.uint8]) -> tuple[Point, ...]:
        _validate_frame(frame)
        search = self._geometry.rect_to_device(
            CARD_SEARCH, width=frame.shape[1], height=frame.shape[0]
        )
        template = self._assets.template("switch_machine")
        if (
            template.shape[0] > search.bottom - search.top
            or template.shape[1] > search.right - search.left
        ):
            raise BuilderDeploymentSafetyError("Builder card template exceeds search region")
        region = frame[search.top : search.bottom, search.left : search.right]
        # Validate template through the shared matcher before collecting every match.
        self._matcher.find_best(region, template, threshold=0.85)
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        locations = np.argwhere(scores >= 0.85)
        candidates = [
            (
                float(scores[top, left]),
                Point(
                    search.left + int(left) + template.shape[1] // 2,
                    search.top + int(top) + template.shape[0] // 2,
                ),
            )
            for top, left in locations
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        arrows = _deduplicate_points((point for _, point in candidates), distance=24)
        offset_x = _scaled(-20, frame.shape[1], _REFERENCE_WIDTH)
        offset_y = _scaled(-45, frame.shape[0], _REFERENCE_HEIGHT)
        return tuple(Point(point.x + offset_x, point.y + offset_y) for point in arrows)


class BuilderDeploymentExecutor:
    def __init__(
        self,
        session: DeviceSession,
        *,
        zones: _ZoneProvider,
        cards: _CardProvider,
        stage_validator: _StageValidator | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._session = session
        self._zones = zones
        self._cards = cards
        self._stage_validator = stage_validator
        self._clock = clock

    def deploy_remaining(
        self,
        frame: NDArray[np.uint8],
        *,
        stage: Literal[1, 2],
        token: CancellationToken,
        allow_empty: bool,
        deadline: float | None = None,
    ) -> int:
        _validate_frame(frame)
        deployed = 0
        while deployed < MAX_STAGE_DEPLOYMENTS:
            self._require_before_deadline(deadline)
            observation_generation = token.checkpoint_generation()
            self._require_before_deadline(deadline)
            current = decode_verified_png(self._session.capture_png())
            self._require_stage(current, stage)
            cards = self._cards.deployable_cards(current)
            if not cards:
                if deployed == 0 and not allow_empty:
                    raise BuilderDeploymentSafetyError("No deployable Builder Base card")
                return deployed
            card = cards[0]
            points = self._zones.points_for_stage(current, stage=stage)
            if not points:
                raise BuilderDeploymentSafetyError(
                    "No verified Builder Base deploy-zone points"
                )
            point = points[deployed % len(points)]
            self._validate_safe(card, current)
            self._validate_safe(point, current)
            self._require_before_deadline(deadline)
            if not self._session.tap_observed(
                token,
                card.x,
                card.y,
                observation_generation=observation_generation,
            ):
                continue
            while True:
                self._require_before_deadline(deadline)
                observation_generation = token.checkpoint_generation()
                self._require_before_deadline(deadline)
                current = decode_verified_png(self._session.capture_png())
                self._require_stage(current, stage)
                fresh_points = self._zones.points_for_stage(current, stage=stage)
                if not fresh_points:
                    raise BuilderDeploymentSafetyError(
                        "No verified Builder Base deploy-zone points"
                    )
                fresh_point = fresh_points[deployed % len(fresh_points)]
                self._validate_safe(fresh_point, current)
                self._require_before_deadline(deadline)
                if self._session.tap_observed(
                    token,
                    fresh_point.x,
                    fresh_point.y,
                    observation_generation=observation_generation,
                ):
                    break
            deployed += 1
        raise BuilderDeploymentSafetyError("Builder deployment input ceiling reached")

    def _require_before_deadline(self, deadline: float | None) -> None:
        if deadline is not None and self._clock() >= deadline:
            raise BuilderDeploymentSafetyError(
                "Builder Base deployment deadline expired"
            )

    def _require_stage(
        self,
        frame: NDArray[np.uint8],
        stage: Literal[1, 2],
    ) -> None:
        if self._stage_validator is None:
            raise BuilderDeploymentSafetyError(
                "No Builder Base deployment stage validator is configured"
            )
        try:
            confirmed = self._stage_validator(frame, stage)
        except Exception as error:
            raise BuilderDeploymentSafetyError(
                "Current Builder Base deployment stage cannot be confirmed"
            ) from error
        if not confirmed:
            raise BuilderDeploymentSafetyError(
                "Builder Base deployment stage is no longer confirmed"
            )

    @staticmethod
    def _validate_safe(point: Point, frame: NDArray[np.uint8]) -> None:
        if not 0 <= point.x < frame.shape[1] or not 0 <= point.y < frame.shape[0]:
            raise BuilderDeploymentSafetyError("Builder deployment point is outside framebuffer")
        exclusions = tuple(
            ScreenGeometry(_REFERENCE_WIDTH, _REFERENCE_HEIGHT).rect_to_device(
                exclusion, width=frame.shape[1], height=frame.shape[0]
            )
            for exclusion in BUILDER_EXCLUSIONS
        )
        if any(point_in_rect(exclusion, point) for exclusion in exclusions):
            raise BuilderDeploymentSafetyError("Builder deployment point overlaps excluded UI")


def _validate_frame(frame: NDArray[np.uint8]) -> None:
    if (
        frame.ndim != 3
        or frame.shape != (_REFERENCE_HEIGHT, _REFERENCE_WIDTH, 3)
        or frame.size == 0
        or frame.dtype != np.uint8
    ):
        raise BuilderDeploymentSafetyError(
            "Builder Base framebuffer must be exactly 1600x900 uint8 BGR"
        )


def _has_three_separated_sides(red: NDArray[np.uint8]) -> bool:
    ys, xs = np.where(red > 0)
    if len(xs) == 0:
        return False
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    separation = max(
        1,
        round(
            _STAGE_ONE_MARGIN
            * min(red.shape[1] / _REFERENCE_WIDTH, red.shape[0] / _REFERENCE_HEIGHT)
        ),
    )
    if right - left < separation * 3 or bottom - top < separation * 3:
        return False
    side_counts = (
        int(np.count_nonzero(red[top:bottom, left : left + separation])),
        int(np.count_nonzero(red[top:bottom, right - separation : right])),
        int(np.count_nonzero(red[top : top + separation, left:right])),
        int(np.count_nonzero(red[bottom - separation : bottom, left:right])),
    )
    return sum(count >= _STAGE_ONE_MIN_PIXELS // 6 for count in side_counts) >= 3


def _stage_one_exterior(
    red: NDArray[np.uint8], battlefield: Rect
) -> tuple[NDArray[np.bool_], NDArray[np.uint8]]:
    ys, xs = np.where(red > 0)
    if len(xs) < 3:
        raise BuilderDeploymentSafetyError("Stage-one red deployment boundary is not verified")
    hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
    if len(hull) < 3:
        raise BuilderDeploymentSafetyError("Stage-one red deployment boundary is not verified")
    enclosed = np.zeros(red.shape, dtype=np.uint8)
    cv2.fillConvexPoly(enclosed, hull, 255)
    sealed_boundary = red.copy()
    cv2.polylines(sealed_boundary, [hull], isClosed=True, color=255, thickness=1)
    exterior = _safe_mask(red.shape, battlefield, ()) & (enclosed == 0)
    if not np.any(exterior):
        raise BuilderDeploymentSafetyError("Stage-one exterior deployment area is not verified")
    return exterior, sealed_boundary


def _safe_mask(
    shape: tuple[int, int], battlefield: Rect, exclusions: Sequence[Rect]
) -> NDArray[np.bool_]:
    mask = np.zeros(shape, dtype=bool)
    mask[battlefield.top : battlefield.bottom, battlefield.left : battlefield.right] = True
    for exclusion in exclusions:
        mask[exclusion.top : exclusion.bottom, exclusion.left : exclusion.right] = False
    return mask


def _farthest_points(
    valid: NDArray[np.bool_], clearance: NDArray[np.float32], *, minimum: int
) -> tuple[Point, ...]:
    work = clearance.copy()
    work[~valid] = -1
    points: list[Point] = []
    for _ in range(max(minimum, 4)):
        _, value, _, location = cv2.minMaxLoc(work)
        if value < 0:
            break
        point = Point(int(location[0]), int(location[1]))
        points.append(point)
        cv2.circle(work, location, max(1, min(work.shape) // 6), -1, thickness=-1)
    if len(points) < minimum:
        raise BuilderDeploymentSafetyError("No sufficiently clear Builder Base deployment point")
    return tuple(points)


def _deduplicate_points(points: Sequence[Point] | object, *, distance: int) -> tuple[Point, ...]:
    unique: list[Point] = []
    for point in cast(Sequence[Point], points):
        if all(math.dist((point.x, point.y), (other.x, other.y)) >= distance for other in unique):
            unique.append(point)
    return tuple(unique)


def _letterbox_rgb(frame: NDArray[np.uint8]) -> tuple[NDArray[np.float32], float, int, int]:
    height, width = frame.shape[:2]
    scale = _STAGE_TWO_INPUT / max(width, height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    pad_x = (_STAGE_TWO_INPUT - resized_width) // 2
    pad_y = (_STAGE_TWO_INPUT - resized_height) // 2
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    canvas = np.full((_STAGE_TWO_INPUT, _STAGE_TWO_INPUT, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = cv2.resize(
        rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    tensor = canvas.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0
    return cast(NDArray[np.float32], tensor), scale, pad_x, pad_y


def _decode_stage_two_outputs(
    outputs: Sequence[object], scale: float, pad_x: int, pad_y: int, shape: tuple[int, int]
) -> NDArray[np.bool_]:
    if len(outputs) != 2:
        raise BuilderDeploymentSafetyError("Unexpected deploy-zone model outputs")
    prediction = np.asarray(outputs[0])
    prototypes = np.asarray(outputs[1])
    if prediction.shape != (1, 37, 33600) or prototypes.shape != (1, 32, 320, 320):
        raise BuilderDeploymentSafetyError("Unexpected deploy-zone model tensor shape")
    if not np.issubdtype(prediction.dtype, np.floating) or not np.issubdtype(
        prototypes.dtype, np.floating
    ):
        raise BuilderDeploymentSafetyError("Non-numeric deploy-zone model output")
    if not np.isfinite(prediction).all() or not np.isfinite(prototypes).all():
        raise BuilderDeploymentSafetyError("Non-finite deploy-zone model output")
    candidates = prediction[0].T
    boxes = candidates[:, :4]
    confidences = candidates[:, 4]
    selected = np.where(confidences >= _STAGE_TWO_CONFIDENCE)[0]
    selected = _nms(boxes, confidences, selected, _STAGE_TWO_NMS_IOU)
    if not selected:
        raise BuilderDeploymentSafetyError("No verified deploy-zone model detection")
    union = np.zeros((_STAGE_TWO_INPUT, _STAGE_TWO_INPUT), dtype=bool)
    proto = prototypes[0].reshape(32, -1)
    for index in selected:
        mask = _sigmoid(candidates[index, 5:] @ proto).reshape(320, 320)
        mask = cast(
            NDArray[np.float32],
            cv2.resize(
                mask,
                (_STAGE_TWO_INPUT, _STAGE_TWO_INPUT),
                interpolation=cv2.INTER_LINEAR,
            ),
        )
        x, y, width, height = boxes[index]
        left = max(0, int(x - width / 2))
        top = max(0, int(y - height / 2))
        right = min(_STAGE_TWO_INPUT, int(math.ceil(x + width / 2)))
        bottom = min(_STAGE_TWO_INPUT, int(math.ceil(y + height / 2)))
        if left < right and top < bottom:
            bounded = np.zeros_like(union)
            bounded[top:bottom, left:right] = mask[top:bottom, left:right] >= 0.5
            union |= bounded
    unpadded = union[
        pad_y : pad_y + round(shape[0] * scale), pad_x : pad_x + round(shape[1] * scale)
    ]
    if unpadded.size == 0:
        raise BuilderDeploymentSafetyError("Empty deploy-zone model mask")
    restored = cv2.resize(
        unpadded.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return cast(NDArray[np.bool_], restored.astype(bool))


def _nms(
    boxes: NDArray[np.float32],
    confidences: NDArray[np.float32],
    indices: NDArray[np.int64],
    threshold: float,
) -> list[int]:
    ordered = sorted(
        (int(index) for index in indices),
        key=lambda index: float(confidences[index]),
        reverse=True,
    )
    kept: list[int] = []
    while ordered:
        current = ordered.pop(0)
        kept.append(current)
        ordered = [index for index in ordered if _iou(boxes[current], boxes[index]) < threshold]
    return kept


def _iou(first: NDArray[np.float32], second: NDArray[np.float32]) -> float:
    first_left, first_top = first[0] - first[2] / 2, first[1] - first[3] / 2
    first_right, first_bottom = first[0] + first[2] / 2, first[1] + first[3] / 2
    second_left, second_top = second[0] - second[2] / 2, second[1] - second[3] / 2
    second_right, second_bottom = second[0] + second[2] / 2, second[1] + second[3] / 2
    intersection = max(0.0, min(first_right, second_right) - max(first_left, second_left)) * max(
        0.0, min(first_bottom, second_bottom) - max(first_top, second_top)
    )
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return 0.0 if union <= 0 else float(intersection / union)


def _sigmoid(values: NDArray[np.float32]) -> NDArray[np.float32]:
    return cast(NDArray[np.float32], 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80))))


def _scaled(value: int, actual: int, reference: int) -> int:
    return max(1, round(value * actual / reference))


def _scaled_area(value: int, width: int, height: int) -> int:
    return max(1, round(value * width * height / (_REFERENCE_WIDTH * _REFERENCE_HEIGHT)))
