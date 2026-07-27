import argparse
import shutil
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

import psutil  # type: ignore[import-untyped]

from autococ.adb.runner import AdbRunner
from autococ.adb.session import DeviceSession
from autococ.builder_base.assets import BuilderBaseAssetRegistry
from autococ.builder_base.deployment import (
    BuilderCardScanner,
    BuilderDeploymentExecutor,
    BuilderDeployZoneDetector,
)
from autococ.builder_base.engine import BuilderBaseEngine
from autococ.builder_base.port import BuilderBaseDevicePort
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
from autococ.main_village.vision import MainVillageVision, ResourceDigitReader
from autococ.runtime import AutomationRuntime, BuilderBaseFactory, MainVillageFactory
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel
from autococ.vision.geometry import ScreenGeometry
from autococ.vision.templates import TemplateMatcher


class DiagnosticViewModel(Protocol):
    def refresh_devices(self) -> list[DeviceCandidate]: ...

    def connect_selected(self, candidate: DeviceCandidate) -> None: ...

    def capture_preview(self) -> bytes: ...


AdbLocator = Callable[[str], str | None]
ExecutableDiscovery = Callable[[], Iterable[Path]]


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


def build_main_village_factory(base_dir: Path) -> MainVillageFactory:
    """Compose Main Village only from the connected session and project assets."""
    template_root = base_dir / "assets" / "templates"
    defaults_root = base_dir / "assets" / "defaults"

    def factory(
        session: DeviceSession,
        settings: MainVillageSettings,
        events: EventBus,
    ) -> MainVillageEngine:
        assets = MainVillageAssetRegistry(template_root)
        vision = MainVillageVision(
            assets,
            resource_reader=ResourceDigitReader(template_root / "scid_chars"),
        )
        catalog = DeploymentCatalog(defaults_root, template_root)
        executor = DeploymentExecutor(
            session,
            assets,
            gem_exclusions=MAIN_VILLAGE_GEM_EXCLUSIONS,
        )
        port = MainVillageDevicePort(
            session,
            vision,
            catalog,
            executor,
            settings,
            settings.deployment_direction,
        )
        continuous = settings.max_battles_per_run == 0
        return MainVillageEngine(
            port,
            settings,
            events,
            continuous=continuous,
            max_battles=None if continuous else settings.max_battles_per_run,
        )

    return factory


def build_builder_base_factory() -> BuilderBaseFactory:
    """Compose Builder Base only from the connected session and packaged assets."""
    assets_dir = application_base_dir() / "assets"
    template_root = assets_dir / "templates"
    model_path = assets_dir / "models" / "deploy_zone.onnx"

    def factory(
        session: DeviceSession,
        settings: BuilderBaseSettings,
        events: EventBus,
    ) -> BuilderBaseEngine:
        geometry = ScreenGeometry(1600, 900)
        assets = BuilderBaseAssetRegistry(template_root)
        matcher = TemplateMatcher()
        vision = BuilderBaseVision(assets, matcher=matcher)
        executor = BuilderDeploymentExecutor(
            session,
            zones=BuilderDeployZoneDetector(model_path, geometry),
            cards=BuilderCardScanner(assets, matcher, geometry),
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


def run_diagnostics(view_model: DiagnosticViewModel, output: Path) -> Path:
    candidates = view_model.refresh_devices()
    if not candidates:
        raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
    candidate = select_mumu_candidate(candidates)
    view_model.connect_selected(candidate)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(view_model.capture_preview())
    return output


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
    view_model = build_view_model(base_dir)
    if arguments.diagnose:
        path = run_diagnostics(view_model, arguments.diagnostic_output)
        print(path.resolve())
        return
    events = EventBus()
    AutoCOCApp(
        view_model,
        BotController(events),
        events,
        lambda session, config, bus: build_runtime(base_dir, session, config, bus),
    ).mainloop()


if __name__ == "__main__":
    main()
