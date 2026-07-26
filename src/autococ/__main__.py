import argparse
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

import psutil  # type: ignore[import-untyped]

from autococ.adb.runner import AdbRunner
from autococ.config.store import ConfigStore
from autococ.controller import BotController
from autococ.emulators.mumu import DeviceCandidate, MuMuAdapter
from autococ.events import EventBus
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel


class DiagnosticViewModel(Protocol):
    def refresh_devices(self) -> list[DeviceCandidate]: ...

    def diagnostic_endpoint_hints(self) -> set[str]: ...

    def connect_selected(self, candidate: DeviceCandidate) -> None: ...

    def capture_preview(self) -> bytes: ...


AdbLocator = Callable[[str], str | None]
ExecutableDiscovery = Callable[[], Iterable[Path]]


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
    runner = AdbRunner(resolve_adb())
    return DashboardViewModel(store, MuMuAdapter(runner))


def run_diagnostics(view_model: DiagnosticViewModel, output: Path) -> Path:
    candidates = view_model.refresh_devices()
    if not candidates:
        raise RuntimeError("Không tìm thấy thiết bị MuMuPlayer")
    candidate = select_diagnostic_candidate(candidates, view_model.diagnostic_endpoint_hints())
    view_model.connect_selected(candidate)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(view_model.capture_preview())
    return output


def select_diagnostic_candidate(
    candidates: list[DeviceCandidate], mumu_endpoints: set[str]
) -> DeviceCandidate:
    if len(candidates) == 1:
        return candidates[0]
    likely_candidates = [
        candidate
        for candidate in candidates
        if candidate.endpoint in mumu_endpoints or candidate.source in {"manual", "process"}
    ]
    if len(likely_candidates) == 1:
        return likely_candidates[0]
    if likely_candidates:
        raise RuntimeError(
            "Có nhiều thiết bị MuMuPlayer khả dĩ; hãy cấu hình một endpoint ADB thủ công."
        )
    raise RuntimeError(
        "Không thể xác định thiết bị MuMuPlayer; hãy cấu hình endpoint ADB thủ công."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=Path("diagnostics") / "mumu.png",
    )
    arguments = parser.parse_args()
    view_model = build_view_model(Path.cwd())
    if arguments.diagnose:
        path = run_diagnostics(view_model, arguments.diagnostic_output)
        print(path.resolve())
        return
    events = EventBus()
    AutoCOCApp(view_model, BotController(events), events).mainloop()


if __name__ == "__main__":
    main()
