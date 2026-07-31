"""Deterministic, preflighted deployment of validated programs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from io import BytesIO
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from autococ.deployment.models import (
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    DelayAction,
    DeploymentAction,
    DeploymentProgram,
    DropHeroAction,
    DropSiegeAction,
    DropSpellAction,
    DropTroopAction,
    UseAbilityAction,
)
from autococ.vision.geometry import Point, Rect, ScreenGeometry

_ICON_THRESHOLD = 0.85
_BOTTOM_BAR_FRACTION = 0.28
_ICON_AMBIGUITY_MARGIN = 0.03
_DEPLOYMENT_INPUT_INTERVAL_S = 0.12


def _action_category(action: DeploymentAction) -> str | None:
    if isinstance(action, DropTroopAction):
        return "troops"
    if isinstance(action, DropSiegeAction):
        return "siege"
    if isinstance(action, DropHeroAction | UseAbilityAction):
        return "heroes"
    if isinstance(action, DropSpellAction):
        return "spells"
    return None


class DeploymentSafetyError(RuntimeError):
    """The program cannot safely produce an input action."""


class CancellationToken(Protocol):
    def checkpoint(self) -> None: ...

    def wait(self, seconds: float) -> None: ...

    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> AbstractContextManager[bool]: ...


class DeviceInput(Protocol):
    def tap(self, token: CancellationToken, x: int, y: int) -> None: ...

    def swipe(
        self,
        token: CancellationToken,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None: ...


class DeploymentAssets(Protocol):
    def deployment_template(self, filename: str) -> NDArray[np.uint8]: ...

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]: ...

    def deployment_siege_templates(self) -> dict[str, NDArray[np.uint8]]: ...


@dataclass(frozen=True, slots=True)
class _PreparedAction:
    action: DeploymentAction
    icon_centers: tuple[Point, ...]
    points: tuple[Point, ...]


class DeploymentExecutor:
    """Execute a program only after every subsequent click is known to be safe."""

    def __init__(
        self,
        session: DeviceInput,
        assets: DeploymentAssets,
        *,
        gem_exclusions: Sequence[Rect] = (),
    ) -> None:
        self._session = session
        self._assets = assets
        self._gem_exclusions = tuple(gem_exclusions)
        self._discovery_swipes = 0
        self._latest_discovery_frame: NDArray[np.uint8] | None = None

    def execute(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
        action_observer: Callable[[str], None] | None = None,
    ) -> None:
        self._validate_frame(frame)
        token.checkpoint()
        self._discovery_swipes = 0
        self._latest_discovery_frame = frame
        prepared = self._prepare(program, frame, token)
        has_tapped = False
        current_category: str | None = None

        def paced_tap(point: Point) -> None:
            nonlocal has_tapped
            if has_tapped:
                token.wait(_DEPLOYMENT_INPUT_INTERVAL_S)
            self._session.tap(token, point.x, point.y)
            has_tapped = True

        for item in prepared:
            token.checkpoint()
            if isinstance(item.action, DelayAction):
                token.wait(item.action.time_ms / 1000)
                continue
            category = _action_category(item.action)
            if category is not None and category != current_category:
                if action_observer is not None:
                    action_observer(category)
                current_category = category
            deploys_each_detected_slot = (
                isinstance(item.action, DropHeroAction)
                and item.action.hero_name == "all"
                or isinstance(item.action, DropSiegeAction)
                and item.action.siege_name == "all"
            )
            if deploys_each_detected_slot:
                for icon_center in item.icon_centers:
                    paced_tap(icon_center)
                    for point in item.points:
                        paced_tap(point)
            else:
                for icon_center in item.icon_centers:
                    paced_tap(icon_center)
                for point in item.points:
                    paced_tap(point)

    def _prepare(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[_PreparedAction, ...]:
        height, width = frame.shape[:2]
        geometry = ScreenGeometry(REFERENCE_WIDTH, REFERENCE_HEIGHT)
        exclusions = tuple(
            geometry.rect_to_device(rect, width=width, height=height)
            for rect in self._gem_exclusions
        )
        prepared: list[_PreparedAction] = []
        for action in program.actions:
            token.checkpoint()
            if isinstance(action, DelayAction):
                prepared.append(_PreparedAction(action, (), ()))
                continue
            if isinstance(action, UseAbilityAction):
                points: tuple[Point, ...] = ()
            else:
                reference_points = self._reference_points(action, program)
                points = tuple(
                    geometry.to_device(Point(x, y), width=width, height=height)
                    for x, y in reference_points
                )
            for point in points:
                self._validate_deployment_point(point, width, height, exclusions)
            centers = self._icon_centers(action, frame, token)
            if self._latest_discovery_frame is not frame:
                latest = self._latest_discovery_frame
                assert latest is not None
                return self._prepare(program, latest, token)
            for center in centers:
                self._validate_deployment_point(center, width, height, exclusions)
            prepared.append(_PreparedAction(action, centers, points))
        return tuple(prepared)

    @staticmethod
    def _reference_points(
        action: DropTroopAction | DropHeroAction | DropSiegeAction | DropSpellAction,
        program: DeploymentProgram,
    ) -> Sequence[Sequence[int]]:
        points: Sequence[Sequence[int]]
        if action.coords == "@custom":
            custom_points = action.custom_points
            if custom_points is None:
                raise DeploymentSafetyError("Custom deployment points are missing")
            points = custom_points
        else:
            coordinate_points = program.coordinate_sets.get(action.coords)
            if coordinate_points is None:
                raise DeploymentSafetyError(f"Program has no coordinates for {action.coords}")
            points = coordinate_points
        if isinstance(action, DropTroopAction) and action.count != -1:
            points = points[: action.count]
        if not points:
            raise DeploymentSafetyError(f"No deployment points for {action.coords}")
        if isinstance(action, DropSiegeAction) and len(points) != 1:
            raise DeploymentSafetyError("Siege action requires exactly one deployment point")
        return points

    def _icon_centers(
        self,
        action: (
            DropTroopAction
            | DropHeroAction
            | DropSiegeAction
            | DropSpellAction
            | UseAbilityAction
        ),
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[Point, ...]:
        if isinstance(action, DropSiegeAction):
            try:
                siege_templates = self._assets.deployment_siege_templates()
            except (KeyError, OSError, ValueError) as error:
                raise DeploymentSafetyError("Unable to load siege deployment templates") from error
            if action.siege_name == "all":
                siege_centers = {
                    center
                    for template in siege_templates.values()
                    if (center := self._find_in_bottom_bar(frame, template)) is not None
                }
                if len(siege_centers) > 1:
                    raise DeploymentSafetyError("Multiple distinct siege slots detected")
                return tuple(siege_centers)
            if action.siege_name not in siege_templates:
                raise DeploymentSafetyError("Named siege is not an allowlisted siege slot")
            return (
                self._find_template_center(
                    action.siege_name,
                    siege_templates[action.siege_name],
                    frame,
                    token,
                ),
            )
        uses_all_heroes = (
            isinstance(action, DropHeroAction)
            and action.hero_name == "all"
            or isinstance(action, UseAbilityAction)
            and "all" in (action.hero_names or [action.hero_name])
        )
        if uses_all_heroes:
            try:
                templates = self._assets.deployment_hero_templates()
            except (KeyError, OSError, ValueError) as error:
                if isinstance(action, DropHeroAction):
                    return ()
                raise DeploymentSafetyError("Hero action requires a detected hero slot") from error
            centers = tuple(
                center
                for template in templates.values()
                if (center := self._find_in_bottom_bar(frame, template)) is not None
            )
            if not centers:
                if isinstance(action, DropHeroAction):
                    return ()
                raise DeploymentSafetyError("Hero action requires a detected hero slot")
            return centers
        if isinstance(action, DropHeroAction | UseAbilityAction):
            names = self._icon_names(action)
            try:
                hero_templates = self._assets.deployment_hero_templates()
            except (KeyError, OSError, ValueError) as error:
                raise DeploymentSafetyError("Named hero is not a detected hero slot") from error
            if any(name not in hero_templates for name in names):
                raise DeploymentSafetyError("Named hero is not a detected hero slot")
            return tuple(
                self._find_template_center(name, hero_templates[name], frame, token)
                for name in names
            )
        return tuple(
            self._find_icon_center(name, frame, token) for name in self._icon_names(action)
        )

    @staticmethod
    def _icon_names(
        action: DropTroopAction | DropHeroAction | DropSpellAction | UseAbilityAction,
    ) -> tuple[str, ...]:
        if isinstance(action, DropTroopAction):
            return (action.troop_name,)
        if isinstance(action, DropSpellAction):
            return (action.spell_name,)
        names: tuple[str, ...]
        if isinstance(action, DropHeroAction):
            names = (action.hero_name,)
        else:
            names = tuple(action.hero_names or [action.hero_name])
        if any(name == "all" for name in names):
            raise DeploymentSafetyError("Hero action requires a detected hero slot")
        return names

    def _find_icon_center(
        self,
        filename: str,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> Point:
        try:
            template = self._assets.deployment_template(filename)
        except (KeyError, OSError, ValueError) as error:
            raise DeploymentSafetyError(f"Missing deployment icon: {filename}") from error
        return self._find_template_center(filename, template, frame, token)

    def _find_template_center(
        self,
        filename: str,
        template: NDArray[np.uint8],
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> Point:
        current = frame
        while True:
            detection = self._find_in_bottom_bar(current, template)
            if detection is not None:
                return detection
            if self._discovery_swipes >= 2:
                raise DeploymentSafetyError(
                    f"Missing or low-confidence deployment icon: {filename}"
                )
            if not callable(getattr(self._session, "capture_png", None)):
                raise DeploymentSafetyError(
                    f"Missing or low-confidence deployment icon: {filename}"
                )
            current = self._swipe_and_recapture(current, token)
            self._discovery_swipes += 1

    def _swipe_and_recapture(
        self, frame: NDArray[np.uint8], token: CancellationToken
    ) -> NDArray[np.uint8]:
        capture = getattr(self._session, "capture_png", None)
        if not callable(capture):
            raise DeploymentSafetyError("Troop bar cannot be recaptured safely")
        height, width = frame.shape[:2]
        try:
            self._session.swipe(
                token,
                round(width * 0.8),
                round(height * 0.86),
                round(width * 0.2),
                round(height * 0.86),
                250,
            )
            png = capture()
            with Image.open(BytesIO(png)) as image:
                image.verify()
            decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            raise DeploymentSafetyError("Troop bar cannot be recaptured safely") from error
        if decoded is None or decoded.size == 0:
            raise DeploymentSafetyError("Troop bar cannot be recaptured safely")
        refreshed = np.asarray(decoded, dtype=np.uint8)
        self._latest_discovery_frame = refreshed
        return refreshed

    def _find_in_bottom_bar(
        self, frame: NDArray[np.uint8], template: NDArray[np.uint8]
    ) -> Point | None:
        height = frame.shape[0]
        top = round(height * (1 - _BOTTOM_BAR_FRACTION))
        bottom_bar = frame[top:, :]
        if template.shape[0] > bottom_bar.shape[0] or template.shape[1] > bottom_bar.shape[1]:
            return None
        if np.ptp(template) == 0:
            return None
        result = cv2.matchTemplate(bottom_bar, template, cv2.TM_CCOEFF_NORMED)
        candidates = np.argwhere(result >= _ICON_THRESHOLD)
        if candidates.size == 0:
            return None
        scored = sorted(
            ((float(result[y, x]), int(x), int(y)) for y, x in candidates), reverse=True
        )
        best_score, best_x, best_y = scored[0]
        for score, x, y in scored[1:]:
            distinct = abs(x - best_x) >= template.shape[1] or abs(y - best_y) >= template.shape[0]
            if distinct and best_score - score <= _ICON_AMBIGUITY_MARGIN:
                raise DeploymentSafetyError("Deployment icon match is ambiguous")
        return Point(best_x + template.shape[1] // 2, best_y + top + template.shape[0] // 2)

    @staticmethod
    def _validate_deployment_point(
        point: Point,
        width: int,
        height: int,
        exclusions: Sequence[Rect],
    ) -> None:
        if not 0 <= point.x < width or not 0 <= point.y < height:
            raise DeploymentSafetyError(f"Deployment point is outside decoded frame: {point}")
        if any(
            rect.left <= point.x < rect.right and rect.top <= point.y < rect.bottom
            for rect in exclusions
        ):
            raise DeploymentSafetyError("Deployment point is inside a configured gem exclusion")

    @staticmethod
    def _validate_frame(frame: NDArray[np.uint8]) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise DeploymentSafetyError("Deployment frame must be a non-empty BGR image")
