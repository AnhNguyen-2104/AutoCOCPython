"""Deterministic, preflighted deployment of validated programs."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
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
_DEPLOYMENT_INPUT_INTERVAL_S = 0.08
_SPELL_BATCH_INPUT_INTERVAL_S = 0.06
_SPELL_BATCH_CONFIRM_INTERVAL_S = 0.5
_SPELL_COUNT_BINARY_THRESHOLD = 100
_SPELL_COUNT_MIN_CONFIDENCE = 0.85
_SPELL_DEPLETION_CONFIRM_INTERVAL_S = 0.25
MAX_SPELL_DROPS = 20
ACTIVE_CARD_MIN_SATURATION = 50
ACTIVE_CARD_MIN_COLORED_FRACTION = 0.20
_FREEZE_SPELL_NAMES = frozenset({"bang.png", "frost_spell.png"})

DeploymentEventObserver = Callable[[str, Mapping[str, object]], None]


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

    def checkpoint_generation(self) -> int: ...

    def wait(self, seconds: float) -> None: ...

    def input_dispatch_lease(
        self,
        *,
        observation_generation: int | None = None,
    ) -> AbstractContextManager[bool]: ...


class DeviceInput(Protocol):
    def capture_png(self) -> bytes: ...

    def tap(self, token: CancellationToken, x: int, y: int) -> None: ...

    def tap_observed(
        self,
        token: CancellationToken,
        x: int,
        y: int,
        *,
        observation_generation: int,
    ) -> bool: ...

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

    def deployment_spell_templates(self) -> dict[str, NDArray[np.uint8]]: ...


class SpellCountReader(Protocol):
    def read_roi(
        self,
        frame: NDArray[np.uint8],
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]] | None: ...


class BattleFrameProvider(Protocol):
    def __call__(
        self,
        token: CancellationToken,
        *,
        allow_opponent: bool,
    ) -> tuple[NDArray[np.uint8], int]: ...


@dataclass(frozen=True, slots=True)
class _IconDetection:
    name: str
    center: Point
    rect: Rect


@dataclass(frozen=True, slots=True)
class _PreparedAction:
    action: DeploymentAction
    icon_centers: tuple[Point, ...]
    points: tuple[Point, ...]
    hero_detections: tuple[_IconDetection, ...] = ()


class DeploymentExecutor:
    """Execute a program only after every subsequent click is known to be safe."""

    def __init__(
        self,
        session: DeviceInput,
        assets: DeploymentAssets,
        *,
        gem_exclusions: Sequence[Rect] = (),
        spell_count_reader: SpellCountReader | None = None,
    ) -> None:
        self._session = session
        self._assets = assets
        self._gem_exclusions = tuple(gem_exclusions)
        self._spell_count_reader = spell_count_reader
        self._discovery_swipes = 0
        self._latest_discovery_frame: NDArray[np.uint8] | None = None

    def execute(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
        action_observer: Callable[[str], None] | None = None,
        event_observer: DeploymentEventObserver | None = None,
        battle_frame_provider: BattleFrameProvider | None = None,
    ) -> None:
        def observe(phase: str, details: Mapping[str, object]) -> None:
            if event_observer is not None:
                event_observer(phase, details)

        try:
            self._execute(
                program,
                frame,
                token,
                action_observer=action_observer,
                event_observer=observe,
                battle_frame_provider=battle_frame_provider,
            )
        except DeploymentSafetyError as error:
            observe("deployment_safety_failed", {"reason": str(error)})
            raise

    def _execute(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
        *,
        action_observer: Callable[[str], None] | None,
        event_observer: DeploymentEventObserver,
        battle_frame_provider: BattleFrameProvider | None,
    ) -> None:
        self._validate_frame(frame)
        token.checkpoint()
        self._discovery_swipes = 0
        self._latest_discovery_frame = frame
        prepared = self._prepare(program, frame, token)
        has_tapped = False
        current_category: str | None = None
        deployed_heroes: list[_IconDetection] = []

        def paced_tap(point: Point) -> None:
            nonlocal has_tapped
            if has_tapped:
                token.checkpoint()
                token.wait(_DEPLOYMENT_INPUT_INTERVAL_S)
            token.checkpoint()
            self._session.tap(token, point.x, point.y)
            has_tapped = True

        def observed_tap_with_interval(
            point: Point,
            observation_generation: int,
            interval_s: float,
        ) -> bool:
            nonlocal has_tapped
            if has_tapped:
                token.checkpoint()
                token.wait(interval_s)
            token.checkpoint()
            dispatched = self._session.tap_observed(
                token,
                point.x,
                point.y,
                observation_generation=observation_generation,
            )
            if dispatched:
                has_tapped = True
            return dispatched

        def paced_observed_tap(point: Point, generation: int) -> bool:
            return observed_tap_with_interval(
                point,
                generation,
                _DEPLOYMENT_INPUT_INTERVAL_S,
            )

        def rapid_spell_tap(point: Point, generation: int) -> bool:
            return observed_tap_with_interval(
                point,
                generation,
                _SPELL_BATCH_INPUT_INTERVAL_S,
            )

        for index, item in enumerate(prepared):
            token.checkpoint()
            if isinstance(item.action, DelayAction):
                next_action = (
                    prepared[index + 1].action if index + 1 < len(prepared) else None
                )
                if (
                    isinstance(next_action, UseAbilityAction)
                    and "all" in (next_action.hero_names or [next_action.hero_name])
                ):
                    event_observer(
                        "hero_ability_wait",
                        {"seconds": item.action.time_ms / 1000},
                    )
                token.checkpoint()
                token.wait(item.action.time_ms / 1000)
                continue
            category = _action_category(item.action)
            if category is not None and category != current_category:
                if action_observer is not None:
                    action_observer(category)
                current_category = category
            if isinstance(item.action, DropSpellAction) and item.action.spell_name == "all":
                self._deploy_all_spells(
                    item.action,
                    program,
                    token,
                    paced_observed_tap,
                    rapid_spell_tap,
                    event_observer,
                    battle_frame_provider,
                    deployment_input_started=lambda: has_tapped,
                )
                continue
            if (
                isinstance(item.action, UseAbilityAction)
                and "all" in (item.action.hero_names or [item.action.hero_name])
            ):
                self._activate_deployed_heroes(
                    deployed_heroes,
                    token,
                    paced_observed_tap,
                    event_observer,
                    battle_frame_provider,
                )
                continue
            deploys_each_detected_slot = (
                isinstance(item.action, DropHeroAction)
                and item.action.hero_name == "all"
                or isinstance(item.action, DropSiegeAction)
                and item.action.siege_name == "all"
            )
            if deploys_each_detected_slot:
                for detection_index, icon_center in enumerate(item.icon_centers):
                    paced_tap(icon_center)
                    for point in item.points:
                        paced_tap(point)
                    if isinstance(item.action, DropHeroAction) and item.points:
                        deployed_heroes.append(item.hero_detections[detection_index])
            else:
                for icon_center in item.icon_centers:
                    paced_tap(icon_center)
                for point in item.points:
                    paced_tap(point)
                if (
                    isinstance(item.action, DropHeroAction)
                    and item.icon_centers
                    and item.points
                ):
                    deployed_heroes.extend(item.hero_detections)

    def _prepare(
        self,
        program: DeploymentProgram,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[_PreparedAction, ...]:
        for index, action in enumerate(program.actions):
            token.checkpoint()
            uses_all_abilities = (
                isinstance(action, UseAbilityAction)
                and "all" in (action.hero_names or [action.hero_name])
            )
            if not uses_all_abilities:
                continue
            previous = program.actions[index - 1] if index > 0 else None
            if not isinstance(previous, DelayAction) or previous.time_ms != 2_000:
                raise DeploymentSafetyError(
                    "All-hero ability action requires an immediately preceding 2000 ms delay"
                )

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
            hero_detections: tuple[_IconDetection, ...] = ()
            if isinstance(action, DropSpellAction) and action.spell_name == "all":
                self._load_spell_templates()
                centers: tuple[Point, ...] = ()
            elif (
                isinstance(action, UseAbilityAction)
                and "all" in (action.hero_names or [action.hero_name])
            ):
                self._load_hero_templates(required=True)
                centers = ()
            elif isinstance(action, DropHeroAction):
                hero_detections = self._hero_detections(action, frame, token)
                centers = tuple(detection.center for detection in hero_detections)
            else:
                centers = self._icon_centers(action, frame, token)
            if self._latest_discovery_frame is not frame:
                latest = self._latest_discovery_frame
                assert latest is not None
                return self._prepare(program, latest, token)
            for center in centers:
                self._validate_deployment_point(center, width, height, exclusions)
            prepared.append(_PreparedAction(action, centers, points, hero_detections))
        return tuple(prepared)

    def _load_spell_templates(self) -> dict[str, NDArray[np.uint8]]:
        try:
            templates = self._assets.deployment_spell_templates()
        except (KeyError, OSError, ValueError) as error:
            raise DeploymentSafetyError("Unable to load spell deployment templates") from error
        if not templates:
            raise DeploymentSafetyError("Spell deployment allowlist is empty")
        return templates

    def _load_hero_templates(
        self, *, required: bool
    ) -> dict[str, NDArray[np.uint8]]:
        try:
            templates = self._assets.deployment_hero_templates()
        except (KeyError, OSError, ValueError) as error:
            if not required:
                return {}
            raise DeploymentSafetyError("Hero action requires a detected hero slot") from error
        if required and not templates:
            raise DeploymentSafetyError("Hero action requires a detected hero slot")
        return templates

    def _hero_detections(
        self,
        action: DropHeroAction,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[_IconDetection, ...]:
        templates = self._load_hero_templates(required=action.hero_name != "all")
        if action.hero_name == "all":
            detections = tuple(
                detection
                for name, template in templates.items()
                if (
                    detection := self._find_detection_in_bottom_bar(
                        name, frame, template
                    )
                )
                is not None
            )
            return tuple(sorted(detections, key=lambda detection: detection.center.x))
        if action.hero_name not in templates:
            raise DeploymentSafetyError("Named hero is not a detected hero slot")
        center = self._find_template_center(
            action.hero_name,
            templates[action.hero_name],
            frame,
            token,
        )
        template = templates[action.hero_name]
        return (
            _IconDetection(
                action.hero_name,
                center,
                Rect(
                    center.x - template.shape[1] // 2,
                    center.y - template.shape[0] // 2,
                    center.x - template.shape[1] // 2 + template.shape[1],
                    center.y - template.shape[0] // 2 + template.shape[0],
                ),
            ),
        )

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

    def _fresh_battle_frame(
        self,
        provider: BattleFrameProvider | None,
        token: CancellationToken,
        *,
        allow_opponent: bool,
    ) -> tuple[NDArray[np.uint8], int]:
        if provider is None:
            raise DeploymentSafetyError("Trusted battle frame provider is unavailable")
        frame, generation = provider(token, allow_opponent=allow_opponent)
        self._validate_frame(frame)
        expected = self._latest_discovery_frame
        if expected is not None and frame.shape[:2] != expected.shape[:2]:
            raise DeploymentSafetyError("Battle frame geometry changed during deployment")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise DeploymentSafetyError("Battle frame observation generation is invalid")
        return frame, generation

    def _active_spell_slots(
        self,
        frame: NDArray[np.uint8],
        token: CancellationToken,
    ) -> tuple[_IconDetection, ...]:
        token.checkpoint()
        detections: list[_IconDetection] = []
        for name, template in self._load_spell_templates().items():
            token.checkpoint()
            detection = self._find_detection_in_bottom_bar(name, frame, template)
            if detection is None or not self._is_colored_active_card(frame, detection.rect):
                continue
            overlaps_existing = any(
                detection.rect.left < existing.rect.right
                and existing.rect.left < detection.rect.right
                and detection.rect.top < existing.rect.bottom
                and existing.rect.top < detection.rect.bottom
                for existing in detections
            )
            if not overlaps_existing:
                detections.append(detection)
        return tuple(sorted(detections, key=lambda detection: detection.center.x))

    def _read_spell_count(
        self,
        frame: NDArray[np.uint8],
        detection: _IconDetection,
    ) -> int | None:
        if self._spell_count_reader is None:
            return None
        height, width = frame.shape[:2]
        candidates = (
            Rect(
                detection.rect.right - 42,
                detection.rect.top - 35,
                detection.rect.right - 2,
                detection.rect.top - 2,
            ),
            Rect(
                detection.rect.right - 26,
                detection.rect.top - 35,
                detection.rect.right - 2,
                detection.rect.top - 2,
            ),
        )
        for index, rect in enumerate(candidates):
            if not (
                0 <= rect.left < rect.right <= width
                and 0 <= rect.top < rect.bottom <= height
            ):
                continue
            reading = self._spell_count_reader.read_roi(
                frame,
                rect,
                binary_threshold=_SPELL_COUNT_BINARY_THRESHOLD,
            )
            if reading is None:
                continue
            value, scores = reading
            if not scores or any(
                not math.isfinite(score) or score < _SPELL_COUNT_MIN_CONFIDENCE
                for score in scores
            ):
                return None
            if 1 <= value <= MAX_SPELL_DROPS and (index == 1 or value >= 10):
                return value
        return None

    @staticmethod
    def _is_colored_active_card(frame: NDArray[np.uint8], rect: Rect) -> bool:
        if (
            rect.left < 0
            or rect.top < 0
            or rect.right > frame.shape[1]
            or rect.bottom > frame.shape[0]
            or rect.left >= rect.right
            or rect.top >= rect.bottom
        ):
            return False
        card = frame[rect.top : rect.bottom, rect.left : rect.right]
        hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        colored_pixels = np.count_nonzero(
            saturation >= ACTIVE_CARD_MIN_SATURATION
        )
        colored_fraction = float(colored_pixels) / float(saturation.size)
        return colored_fraction >= ACTIVE_CARD_MIN_COLORED_FRACTION

    def _deploy_all_spells(
        self,
        action: DropSpellAction,
        program: DeploymentProgram,
        token: CancellationToken,
        paced_observed_tap: Callable[[Point, int], bool],
        rapid_spell_tap: Callable[[Point, int], bool],
        observer: DeploymentEventObserver,
        battle_frame_provider: BattleFrameProvider | None,
        deployment_input_started: Callable[[], bool],
    ) -> None:
        current = self._latest_discovery_frame
        assert current is not None
        height, width = current.shape[:2]
        geometry = ScreenGeometry(REFERENCE_WIDTH, REFERENCE_HEIGHT)
        exclusions = tuple(
            geometry.rect_to_device(rect, width=width, height=height)
            for rect in self._gem_exclusions
        )
        rage_points = tuple(
            geometry.to_device(Point(x, y), width=width, height=height)
            for x, y in self._reference_points(action, program)
        )
        freeze_source = program.coordinate_sets.get("@freeze")
        freeze_points = (
            tuple(
                geometry.to_device(Point(x, y), width=width, height=height)
                for x, y in freeze_source
            )
            if freeze_source
            else rage_points
        )
        for point in (*rage_points, *freeze_points):
            self._validate_deployment_point(point, width, height, exclusions)

        observer("spell_rescan_started", {})
        drop_count = 0
        target_indexes = {"rage": 0, "freeze": 0}
        while True:
            frame, observation_generation = self._fresh_battle_frame(
                battle_frame_provider,
                token,
                allow_opponent=not deployment_input_started(),
            )
            slots = self._active_spell_slots(frame, token)
            if not slots:
                token.checkpoint()
                token.wait(_SPELL_DEPLETION_CONFIRM_INTERVAL_S)
                frame, observation_generation = self._fresh_battle_frame(
                    battle_frame_provider,
                    token,
                    allow_opponent=not deployment_input_started(),
                )
                slots = self._active_spell_slots(frame, token)
                if not slots:
                    observer("spell_slots_depleted", {"drop_count": drop_count})
                    return
            if drop_count >= MAX_SPELL_DROPS:
                raise DeploymentSafetyError(
                    f"Spell slot remained active after {MAX_SPELL_DROPS} drops"
                )
            selected = slots[0]
            self._validate_deployment_point(
                selected.center,
                width,
                height,
                exclusions,
            )
            family = "freeze" if selected.name in _FREEZE_SPELL_NAMES else "rage"
            targets = freeze_points if family == "freeze" else rage_points
            target_index = target_indexes[family]
            target = targets[target_index % len(targets)]
            spell_count = self._read_spell_count(frame, selected)
            if spell_count is not None:
                if drop_count + spell_count > MAX_SPELL_DROPS:
                    raise DeploymentSafetyError(
                        f"Spell batch would exceed {MAX_SPELL_DROPS} drops"
                    )
                if rapid_spell_tap(selected.center, observation_generation):
                    for _ in range(spell_count):
                        target = targets[target_index % len(targets)]
                        self._validate_deployment_point(
                            target,
                            frame.shape[1],
                            frame.shape[0],
                            exclusions,
                        )
                        if not rapid_spell_tap(target, observation_generation):
                            break
                        target_index += 1
                        target_indexes[family] = target_index
                        drop_count += 1
                        observer(
                            "spell_detected",
                            {"spell_name": selected.name, "drop_number": drop_count},
                        )
                token.checkpoint()
                token.wait(_SPELL_BATCH_CONFIRM_INTERVAL_S)
                continue
            if not paced_observed_tap(selected.center, observation_generation):
                continue
            self._validate_deployment_point(
                target,
                frame.shape[1],
                frame.shape[0],
                exclusions,
            )
            while not paced_observed_tap(target, observation_generation):
                frame, observation_generation = self._fresh_battle_frame(
                    battle_frame_provider,
                    token,
                    allow_opponent=False,
                )
                self._validate_deployment_point(
                    target,
                    frame.shape[1],
                    frame.shape[0],
                    exclusions,
                )
            target_indexes[family] = target_index + 1
            drop_count += 1
            observer(
                "spell_detected",
                {"spell_name": selected.name, "drop_number": drop_count},
            )

    def _activate_deployed_heroes(
        self,
        deployed: Sequence[_IconDetection],
        token: CancellationToken,
        paced_observed_tap: Callable[[Point, int], bool],
        observer: DeploymentEventObserver,
        battle_frame_provider: BattleFrameProvider | None,
    ) -> None:
        unique: dict[Point, _IconDetection] = {
            detection.center: detection for detection in deployed
        }
        pending = sorted(unique.values(), key=lambda item: item.center.x)
        activated = 0
        first_capture = True
        while first_capture or pending:
            first_capture = False
            frame, observation_generation = self._fresh_battle_frame(
                battle_frame_provider,
                token,
                allow_opponent=False,
            )
            if not pending:
                break
            retry: list[_IconDetection] = []
            for index, deployed_detection in enumerate(pending):
                token.checkpoint()
                if paced_observed_tap(
                    deployed_detection.center,
                    observation_generation,
                ):
                    activated += 1
                    continue
                retry.append(deployed_detection)
                retry.extend(pending[index + 1 :])
                break
            pending = retry
        observer(
            "hero_ability_completed",
            {"activated": activated, "skipped": 0},
        )

    def _find_detection_in_bottom_bar(
        self,
        name: str,
        frame: NDArray[np.uint8],
        template: NDArray[np.uint8],
    ) -> _IconDetection | None:
        height = frame.shape[0]
        top = round(height * (1 - _BOTTOM_BAR_FRACTION))
        bottom_bar = frame[top:, :]
        if template.ndim != 3 or template.shape[2] != 3 or template.size == 0:
            raise DeploymentSafetyError(f"Invalid deployment template: {name}")
        if template.shape[0] > bottom_bar.shape[0] or template.shape[1] > bottom_bar.shape[1]:
            return None
        if np.ptp(template) == 0:
            return None
        try:
            result = cv2.matchTemplate(bottom_bar, template, cv2.TM_CCOEFF_NORMED)
        except cv2.error as error:
            raise DeploymentSafetyError(f"Invalid deployment template: {name}") from error
        candidates = np.argwhere(result >= _ICON_THRESHOLD)
        if candidates.size == 0:
            return None
        scored = sorted(
            ((float(result[y, x]), int(x), int(y)) for y, x in candidates),
            reverse=True,
        )
        best_score, best_x, best_y = scored[0]
        for score, x, y in scored[1:]:
            distinct = (
                abs(x - best_x) >= template.shape[1]
                or abs(y - best_y) >= template.shape[0]
            )
            if distinct and best_score - score <= _ICON_AMBIGUITY_MARGIN:
                raise DeploymentSafetyError("Deployment icon match is ambiguous")
        rect = Rect(
            best_x,
            best_y + top,
            best_x + template.shape[1],
            best_y + top + template.shape[0],
        )
        return _IconDetection(
            name,
            Point(
                best_x + template.shape[1] // 2,
                best_y + top + template.shape[0] // 2,
            ),
            rect,
        )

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
