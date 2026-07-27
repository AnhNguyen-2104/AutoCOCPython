"""Deterministic, preflighted deployment of validated programs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from autococ.deployment.models import (
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    DelayAction,
    DeploymentAction,
    DeploymentProgram,
    DropHeroAction,
    DropSpellAction,
    DropTroopAction,
    UseAbilityAction,
)
from autococ.vision.geometry import Point, Rect, ScreenGeometry
from autococ.vision.templates import TemplateMatcher

_ICON_THRESHOLD = 0.85
_BOTTOM_BAR_FRACTION = 0.28


class DeploymentSafetyError(RuntimeError):
    """The program cannot safely produce an input action."""


class CancellationToken(Protocol):
    def checkpoint(self) -> None: ...

    def wait(self, seconds: float) -> None: ...


class DeviceInput(Protocol):
    def tap(self, token: CancellationToken, x: int, y: int) -> None: ...


class DeploymentAssets(Protocol):
    def deployment_template(self, filename: str) -> NDArray[np.uint8]: ...

    def deployment_hero_templates(self) -> dict[str, NDArray[np.uint8]]: ...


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
        matcher: TemplateMatcher | None = None,
    ) -> None:
        self._session = session
        self._assets = assets
        self._gem_exclusions = tuple(gem_exclusions)
        self._matcher = matcher or TemplateMatcher()

    def execute(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> None:
        self._validate_frame(frame)
        token.checkpoint()
        prepared = self._prepare(program, frame, token)
        for item in prepared:
            token.checkpoint()
            if isinstance(item.action, DelayAction):
                token.wait(item.action.time_ms / 1000)
                continue
            for icon_center in item.icon_centers:
                self._session.tap(token, icon_center.x, icon_center.y)
            for point in item.points:
                self._session.tap(token, point.x, point.y)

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
            for center in centers:
                self._validate_deployment_point(center, width, height, exclusions)
            prepared.append(_PreparedAction(action, centers, points))
        return tuple(prepared)

    @staticmethod
    def _reference_points(
        action: DropTroopAction | DropHeroAction | DropSpellAction,
        program: DeploymentProgram,
    ) -> list[list[int]]:
        points: list[list[int]]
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
        return points

    def _icon_centers(
        self,
        action: DropTroopAction | DropHeroAction | DropSpellAction | UseAbilityAction,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[Point, ...]:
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
                raise DeploymentSafetyError("Hero action requires a detected hero slot") from error
            centers = tuple(
                center
                for template in templates.values()
                if (center := self._find_in_bottom_bar(frame, template)) is not None
            )
            if not centers:
                raise DeploymentSafetyError("Hero action requires a detected hero slot")
            return centers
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
        detection = self._find_in_bottom_bar(frame, template)
        if detection is not None:
            return detection
        raise DeploymentSafetyError(f"Missing or low-confidence deployment icon: {filename}")

    def _find_in_bottom_bar(
        self, frame: NDArray[np.uint8], template: NDArray[np.uint8]
    ) -> Point | None:
        height = frame.shape[0]
        top = round(height * (1 - _BOTTOM_BAR_FRACTION))
        bottom_bar = frame[top:, :]
        if template.shape[0] > bottom_bar.shape[0] or template.shape[1] > bottom_bar.shape[1]:
            return None
        try:
            detection = self._matcher.find_best(
                bottom_bar,
                template,
                threshold=_ICON_THRESHOLD,
            )
        except ValueError:
            return None
        if detection is None:
            return None
        return Point(detection.center.x, detection.center.y + top)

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
