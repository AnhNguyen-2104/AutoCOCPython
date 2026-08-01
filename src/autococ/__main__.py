import argparse
import shutil
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import psutil  # type: ignore[import-untyped]

from autococ.activity_log import ActivityJournal
from autococ.adb.runner import AdbRunner
from autococ.adb.session import DeviceSession
from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.deployment import (
    BuilderCardScanner,
    BuilderDeploymentExecutor,
    BuilderDeploymentSafetyError,
    BuilderDeployZoneDetector,
    decode_verified_png,
)
from autococ.builder_base.engine import BuilderBaseEngine
from autococ.builder_base.models import BuilderObservation, BuilderScene
from autococ.builder_base.port import (
    MIN_SCENE_CONFIDENCE,
    BuilderBaseDevicePort,
    observation_confirms_deployment_stage,
)
from autococ.builder_base.vision import BuilderBaseVision
from autococ.config.models import AppConfig, BuilderBaseSettings, MainVillageSettings
from autococ.config.store import ConfigStore
from autococ.controller import BotController
from autococ.deployment.catalog import DeploymentCatalog
from autococ.deployment.executor import DeploymentExecutor
from autococ.emulators.mumu import (
    DeviceCandidate,
    MuMuAdapter,
    select_mumu_candidate,
)
from autococ.events import EventBus
from autococ.main_village.assets import MainVillageAssetRegistry
from autococ.main_village.engine import MainVillageEngine
from autococ.main_village.port import MAIN_VILLAGE_GEM_EXCLUSIONS, MainVillageDevicePort
from autococ.main_village.vision import (
    MainVillageVision,
    ResourceDigitReader,
    ResultResourceReader,
)
from autococ.runtime import AutomationRuntime, BuilderBaseFactory, MainVillageFactory
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel
from autococ.vision.geometry import Point, ScreenGeometry
from autococ.vision.templates import TemplateMatcher


class DiagnosticViewModel(Protocol):
    def refresh_devices(self) -> list[DeviceCandidate]: ...

    def connect_selected(self, candidate: DeviceCandidate) -> None: ...

    def capture_preview(self) -> bytes: ...


class ReadOnlyDiagnosticViewModel:
    """Connect and capture for diagnostics without loading mutable app config."""

    def __init__(self, adapter: MuMuAdapter) -> None:
        self._adapter = adapter
        self._session: DeviceSession | None = None

    def refresh_devices(self) -> list[DeviceCandidate]:
        return self._adapter.discover()

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        self._session = self._adapter.connect(candidate)

    def capture_preview(self) -> bytes:
        if self._session is None:
            raise RuntimeError("MuMuPlayer chưa kết nối")
        return self._session.capture_png()


AdbLocator = Callable[[str], str | None]
ExecutableDiscovery = Callable[[], Iterable[Path]]


@dataclass(frozen=True, slots=True)
class BuilderDiagnosticReport:
    screenshot: Path
    scene: BuilderScene
    confidence: float
    required_center: Point | None
    confirmed: bool

    def format(self) -> str:
        center = (
            "none"
            if self.required_center is None
            else f"({self.required_center.x},{self.required_center.y})"
        )
        confirmed = "true" if self.confirmed else "false"
        return (
            f"screenshot={self.screenshot.resolve()} "
            f"scene={self.scene.value} "
            f"confidence={self.confidence:.3f} "
            f"required_center={center} "
            f"confirmed={confirmed}"
        )


def application_base_dir(
    *,
    frozen: bool | None = None,
    executable: Path | None = None,
    source_file: Path | None = None,
) -> Path:
    """Return the packaged executable directory or the source project root."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if is_frozen:
        return (executable or Path(sys.executable)).resolve().parent
    return (source_file or Path(__file__)).resolve().parents[2]


def resolve_builder_assets_dir(*, module_file: Path | None = None) -> Path:
    """Resolve installed Builder assets first, then the source checkout assets."""
    resolved_module = (module_file or Path(__file__)).resolve()
    installed_assets = resolved_module.parent / "assets"
    if _builder_asset_root_is_valid(installed_assets):
        return installed_assets.resolve()
    source_base = (
        application_base_dir()
        if module_file is None
        else application_base_dir(source_file=resolved_module)
    )
    source_assets = source_base / "assets"
    if not _builder_asset_root_is_valid(source_assets):
        raise RuntimeError("Packaged Builder Base assets are unavailable")
    return source_assets.resolve()


def _builder_asset_root_is_valid(root: Path) -> bool:
    return (
        (root / "templates").is_dir()
        and (root / "models" / "deploy_zone.onnx").is_file()
    )


def running_mumu_executables() -> list[Path]:
    """Return executable paths for running MuMu/Nemu processes without scanning disks."""
    executables: list[Path] = []
    for process in psutil.process_iter(["name", "exe"]):
        name = str(process.info["name"] or "").lower()
        executable = process.info["exe"]
        if executable and ("mumu" in name or "nemu" in name):
            executables.append(Path(str(executable)))
    return executables


def resolve_adb(
    *,
    which: AdbLocator = shutil.which,
    working_directory: Path | None = None,
    running_executables: ExecutableDiscovery = running_mumu_executables,
) -> Path:
    """Locate ADB from PATH, bundled tools, or a running MuMu/Nemu installation."""
    discovered = which("adb")
    if discovered is not None:
        return Path(discovered)

    base_dir = working_directory or Path.cwd()
    bundled = base_dir / "tools" / "adb" / "adb.exe"
    if bundled.is_file():
        return bundled

    for executable in running_executables():
        adjacent_adb = executable.with_name("adb.exe")
        if adjacent_adb.is_file():
            return adjacent_adb

    raise RuntimeError("Không tìm thấy adb.exe trong PATH, tools/adb, hoặc MuMuPlayer đang chạy")


def build_view_model(base_dir: Path) -> DashboardViewModel:
    store = ConfigStore(base_dir / "data" / "app.json")
    runner = AdbRunner(resolve_adb(working_directory=base_dir))
    return DashboardViewModel(store, MuMuAdapter(runner))


def build_diagnostic_view_model(base_dir: Path) -> ReadOnlyDiagnosticViewModel:
    """Compose the read-only diagnostic path without constructing ConfigStore."""
    runner = AdbRunner(resolve_adb(working_directory=base_dir))
    return ReadOnlyDiagnosticViewModel(MuMuAdapter(runner))


def build_main_village_factory(base_dir: Path) -> MainVillageFactory:
    """Compose Main Village only from the connected session and project assets."""
    template_root = base_dir / "assets" / "templates"
    defaults_root = base_dir / "assets" / "defaults"

    def factory(
        session: DeviceSession,
        settings: MainVillageSettings,
        events: EventBus,
    ) -> MainVillageEngine:
        effective_settings = MainVillageSettings.model_validate(settings.model_dump())
        assets = MainVillageAssetRegistry(template_root)
        resource_reader = ResourceDigitReader(template_root / "digits")
        vision = MainVillageVision(
            assets,
            resource_reader=resource_reader,
            result_resource_reader=ResultResourceReader(assets, resource_reader),
        )
        catalog = DeploymentCatalog(defaults_root, template_root)
        executor = DeploymentExecutor(
            session,
            assets,
            gem_exclusions=MAIN_VILLAGE_GEM_EXCLUSIONS,
            spell_count_reader=resource_reader,
        )
        port = MainVillageDevicePort(
            session,
            vision,
            catalog,
            executor,
            effective_settings,
            effective_settings.deployment_direction,
            events,
        )
        normalized_run_limit = effective_settings.max_battles_per_run
        continuous = normalized_run_limit == 0
        return MainVillageEngine(
            port,
            effective_settings,
            events,
            continuous=continuous,
            max_battles=None if continuous else normalized_run_limit,
        )

    return factory


def build_builder_base_factory() -> BuilderBaseFactory:
    """Compose Builder Base only from the connected session and packaged assets."""
    assets_dir = resolve_builder_assets_dir()
    template_root = assets_dir / "templates"
    model_path = assets_dir / "models" / "deploy_zone.onnx"

    def factory(
        session: DeviceSession,
        settings: BuilderBaseSettings,
        events: EventBus,
    ) -> BuilderBaseEngine:
        frame_size = session.frame_size()
        if (frame_size.width, frame_size.height) != (1600, 900):
            raise RuntimeError(
                "Builder Base framebuffer must be exactly 1600x900 before startup"
            )
        geometry = ScreenGeometry(1600, 900)
        assets = BuilderBaseAssetRegistry(template_root)
        matcher = TemplateMatcher()
        vision = BuilderBaseVision(assets, matcher=matcher)
        executor = BuilderDeploymentExecutor(
            session,
            zones=BuilderDeployZoneDetector(model_path, geometry),
            cards=BuilderCardScanner(assets, matcher, geometry),
            stage_validator=lambda frame, stage: observation_confirms_deployment_stage(
                vision.observe(frame),
                stage,
            ),
        )
        port = BuilderBaseDevicePort(session, vision, executor, settings)
        return BuilderBaseEngine(
            port,
            settings,
            events,
            max_battles=settings.max_battles_per_run,
        )

    return factory


def build_runtime(
    base_dir: Path,
    session: DeviceSession,
    config: AppConfig,
    events: EventBus,
) -> AutomationRuntime:
    return AutomationRuntime(
        session,
        config,
        events,
        main_village_factory=build_main_village_factory(base_dir),
        builder_base_factory=build_builder_base_factory(),
    )


def run_diagnostics(
    view_model: DiagnosticViewModel,
    output: Path,
    *,
    vision: BuilderBaseVision | None = None,
) -> BuilderDiagnosticReport:
    candidates = view_model.refresh_devices()
    if not candidates:
        raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
    candidate = select_mumu_candidate(candidates)
    view_model.connect_selected(candidate)
    payload = view_model.capture_preview()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    builder_vision = vision
    if builder_vision is None:
        assets_dir = resolve_builder_assets_dir()
        builder_vision = BuilderBaseVision(
            BuilderBaseAssetRegistry(assets_dir / "templates")
        )
    try:
        observation = builder_vision.observe(decode_verified_png(payload))
    except (BuilderDeploymentSafetyError, ValueError):
        return BuilderDiagnosticReport(
            screenshot=output,
            scene=BuilderScene.UNKNOWN,
            confidence=0.0,
            required_center=None,
            confirmed=False,
        )
    required_center = _diagnostic_required_center(observation)
    return BuilderDiagnosticReport(
        screenshot=output,
        scene=observation.scene,
        confidence=observation.confidence,
        required_center=required_center,
        confirmed=(
            observation.scene is not BuilderScene.UNKNOWN
            and observation.confidence >= MIN_SCENE_CONFIDENCE
            and required_center is not None
        ),
    )


def _diagnostic_required_center(observation: BuilderObservation) -> Point | None:
    if observation.scene is BuilderScene.HOME:
        return observation.attack_center
    if observation.scene is BuilderScene.MATCH_MENU:
        return observation.find_center
    if observation.scene is BuilderScene.STAGE1_PREP:
        return observation.deployable_cards[0] if observation.deployable_cards else None
    if observation.scene in (BuilderScene.BATTLE, BuilderScene.STAGE2_BATTLE):
        return observation.ability_center
    if observation.scene is BuilderScene.RESULT:
        return observation.return_center
    return None


def select_diagnostic_candidate(
    candidates: list[DeviceCandidate], mumu_endpoints: set[str]
) -> DeviceCandidate:
    del mumu_endpoints
    return select_mumu_candidate(candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=Path("diagnostics") / "mumu.png",
    )
    arguments = parser.parse_args()
    base_dir = application_base_dir()
    if arguments.diagnose:
        diagnostic_view_model = build_diagnostic_view_model(base_dir)
        report = run_diagnostics(diagnostic_view_model, arguments.diagnostic_output)
        print(report.format())
        if not report.confirmed:
            raise SystemExit(2)
        return
    view_model = build_view_model(base_dir)
    events = EventBus()
    activity_journal = ActivityJournal(base_dir)
    AutoCOCApp(
        view_model,
        BotController(events),
        events,
        lambda session, config, bus: build_runtime(base_dir, session, config, bus),
        activity_journal,
    ).mainloop()


if __name__ == "__main__":
    main()
