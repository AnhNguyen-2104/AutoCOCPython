from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import cv2
import numpy as np
import pytest

import autococ.__main__ as entry_point
from autococ.__main__ import resolve_adb, run_diagnostics, select_diagnostic_candidate
from autococ.activity_log import ActivityJournal
from autococ.builder_base.models import BuilderScene
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate
from autococ.events import BotState
from autococ.ui.app import AutoCOCApp

PROJECT_ROOT = Path(__file__).parents[1]
BUILDER_FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "builder_base"


class FakeViewModel:
    def refresh_devices(self) -> list[DeviceCandidate]:
        return [DeviceCandidate("127.0.0.1:7555", True, "process")]

    def connect_selected(self, candidate: DeviceCandidate) -> None:
        assert candidate.endpoint == "127.0.0.1:7555"

    def capture_preview(self) -> bytes:
        return (BUILDER_FIXTURES / "home_1600x900.png").read_bytes()

    def diagnostic_endpoint_hints(self) -> set[str]:
        return {"127.0.0.1:7555"}


def test_diagnostics_writes_screenshot(tmp_path: Path) -> None:
    result = run_diagnostics(FakeViewModel(), tmp_path / "mumu.png")

    assert result.screenshot.read_bytes().startswith(b"\x89PNG")
    assert result.scene is BuilderScene.HOME
    assert result.confidence >= 0.90
    assert result.required_center is not None
    assert result.confirmed


def test_diagnostics_runs_builder_vision_without_any_input_or_launch(
    tmp_path: Path,
) -> None:
    class ReadOnlyViewModel(FakeViewModel):
        def tap(self, *_args: object) -> None:
            raise AssertionError("diagnostics must not tap")

        def swipe(self, *_args: object) -> None:
            raise AssertionError("diagnostics must not swipe")

        def press_back(self) -> None:
            raise AssertionError("diagnostics must not press Back")

        def launch_package(self, *_args: object) -> None:
            raise AssertionError("diagnostics must not launch the game")

        def save_config(self) -> None:
            raise AssertionError("diagnostics must not save configuration")

    result = run_diagnostics(ReadOnlyViewModel(), tmp_path / "builder-home.png")

    assert result.scene is BuilderScene.HOME
    assert result.required_center is not None
    assert result.confirmed


def test_diagnostics_reports_unknown_and_fails_closed_for_non_builder_frame(
    tmp_path: Path,
) -> None:
    ok, encoded = cv2.imencode(".png", np.zeros((900, 1600, 3), dtype=np.uint8))
    assert ok

    class UnknownViewModel(FakeViewModel):
        def capture_preview(self) -> bytes:
            return encoded.tobytes()

    result = run_diagnostics(UnknownViewModel(), tmp_path / "unknown.png")

    assert result.scene is BuilderScene.UNKNOWN
    assert result.confidence == 0.0
    assert result.required_center is None
    assert not result.confirmed


def test_diagnostics_selects_mumu_hint_when_other_adb_device_is_first(tmp_path: Path) -> None:
    class MultipleDevicesViewModel(FakeViewModel):
        def __init__(self) -> None:
            self.connected: list[str] = []

        def refresh_devices(self) -> list[DeviceCandidate]:
            return [
                DeviceCandidate("phone-serial", True, "adb"),
                DeviceCandidate("127.0.0.1:7555", True, "process"),
            ]

        def connect_selected(self, candidate: DeviceCandidate) -> None:
            self.connected.append(candidate.endpoint)

    view_model = MultipleDevicesViewModel()

    run_diagnostics(view_model, tmp_path / "mumu.png")

    assert view_model.connected == ["127.0.0.1:7555"]


def test_diagnostics_refuses_ambiguous_multi_device_selection(tmp_path: Path) -> None:
    class AmbiguousViewModel(FakeViewModel):
        def refresh_devices(self) -> list[DeviceCandidate]:
            return [
                DeviceCandidate("phone-serial", True, "adb"),
                DeviceCandidate("other-emulator", True, "adb"),
            ]

        def diagnostic_endpoint_hints(self) -> set[str]:
            return set()

        def connect_selected(self, candidate: DeviceCandidate) -> None:
            raise AssertionError(f"must not connect to {candidate.endpoint}")

    with pytest.raises(RuntimeError, match="Không thể xác định thiết bị MuMuPlayer"):
        run_diagnostics(AmbiguousViewModel(), tmp_path / "mumu.png")


def test_diagnostic_selection_refuses_multiple_mumu_likely_candidates() -> None:
    candidates = [
        DeviceCandidate("127.0.0.1:7555", True, "process"),
        DeviceCandidate("127.0.0.1:16384", True, "process"),
    ]

    with pytest.raises(RuntimeError, match="Có nhiều thiết bị MuMuPlayer khả dĩ"):
        select_diagnostic_candidate(candidates, set())


def test_diagnostic_selection_refuses_a_sole_unverified_phone() -> None:
    candidates = [DeviceCandidate("phone-serial", True, "adb")]

    with pytest.raises(RuntimeError, match="Không thể xác định thiết bị MuMuPlayer"):
        select_diagnostic_candidate(candidates, set())


def test_diagnostic_selection_gives_explicit_manual_endpoint_precedence() -> None:
    manual = DeviceCandidate("127.0.0.1:16384", False, "manual")
    candidates = [
        DeviceCandidate("127.0.0.1:7555", True, "process"),
        manual,
        DeviceCandidate("phone-serial", True, "adb"),
    ]

    assert select_diagnostic_candidate(candidates, set()) is manual


def test_diagnostics_does_not_trust_an_unverified_process_port_hint(
    tmp_path: Path,
) -> None:
    class UnverifiedHintViewModel(FakeViewModel):
        def refresh_devices(self) -> list[DeviceCandidate]:
            return [
                DeviceCandidate("phone-serial", True, "adb"),
                DeviceCandidate("127.0.0.1:16384", True, "adb"),
            ]

        def diagnostic_endpoint_hints(self) -> set[str]:
            return {"127.0.0.1:16384"}

        def connect_selected(self, candidate: DeviceCandidate) -> None:
            raise AssertionError(f"must not connect to {candidate.endpoint}")

    with pytest.raises(RuntimeError, match="Không thể xác định thiết bị MuMuPlayer"):
        run_diagnostics(UnverifiedHintViewModel(), tmp_path / "mumu.png")


def test_resolve_adb_uses_path_before_other_sources(tmp_path: Path) -> None:
    path_adb = tmp_path / "path-adb.exe"
    found = resolve_adb(
        which=lambda _name: str(path_adb),
        working_directory=tmp_path,
        running_executables=lambda: [tmp_path / "MuMuNxMain.exe"],
    )

    assert found == path_adb


def test_resolve_adb_finds_adb_next_to_running_mumu(tmp_path: Path) -> None:
    mumu_executable = tmp_path / "nx_main" / "MuMuNxMain.exe"
    mumu_executable.parent.mkdir()
    adjacent_adb = mumu_executable.with_name("adb.exe")
    adjacent_adb.write_bytes(b"")

    found = resolve_adb(
        which=lambda _name: None,
        working_directory=tmp_path,
        running_executables=lambda: [mumu_executable],
    )

    assert found == adjacent_adb


def test_resolve_adb_uses_bundled_tools_when_path_is_empty(tmp_path: Path) -> None:
    bundled_adb = tmp_path / "tools" / "adb" / "adb.exe"
    bundled_adb.parent.mkdir(parents=True)
    bundled_adb.write_bytes(b"")

    found = resolve_adb(
        which=lambda _name: None,
        working_directory=tmp_path,
        running_executables=lambda: [],
    )

    assert found == bundled_adb


def test_resolve_adb_explains_when_no_safe_source_exists(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="PATH, tools/adb, hoặc MuMuPlayer"):
        resolve_adb(
            which=lambda _name: None,
            working_directory=tmp_path,
            running_executables=lambda: [],
        )


def test_running_mumu_executables_filters_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    processes = [
        SimpleNamespace(info={"name": "MuMuNxMain.exe", "exe": "D:/MuMu/nx_main/MuMuNxMain.exe"}),
        SimpleNamespace(info={"name": "notepad.exe", "exe": "C:/Windows/notepad.exe"}),
    ]
    monkeypatch.setattr(entry_point.psutil, "process_iter", lambda _attrs: processes)

    assert entry_point.running_mumu_executables() == [Path("D:/MuMu/nx_main/MuMuNxMain.exe")]


def test_build_view_model_creates_persistent_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adb = tmp_path / "adb.exe"
    adb.write_bytes(b"")
    monkeypatch.setattr(
        entry_point,
        "resolve_adb",
        lambda *, working_directory=None: adb,
    )

    view_model = entry_point.build_view_model(tmp_path)

    assert view_model.store.path == tmp_path / "data" / "app.json"
    assert view_model.store.path.exists()


def test_build_view_model_resolves_bundled_adb_from_base_dir_when_cwd_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "application"
    other_cwd = tmp_path / "elsewhere"
    bundled_adb = base_dir / "tools" / "adb" / "adb.exe"
    bundled_adb.parent.mkdir(parents=True)
    bundled_adb.write_bytes(b"")
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    def deterministic_resolver(*, working_directory: Path | None = None) -> Path:
        return resolve_adb(
            which=lambda _name: None,
            working_directory=working_directory,
            running_executables=lambda: [],
        )

    monkeypatch.setattr(entry_point, "resolve_adb", deterministic_resolver)

    view_model = entry_point.build_view_model(base_dir)

    assert view_model.adapter.runner.adb_path == bundled_adb


def test_application_base_dir_is_independent_of_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    source_file = project_root / "src" / "autococ" / "__main__.py"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert entry_point.application_base_dir(source_file=source_file) == project_root
    assert entry_point.application_base_dir(
        frozen=True,
        executable=tmp_path / "packaged" / "autococ.exe",
    ) == tmp_path / "packaged"


def test_main_composes_the_activity_journal_from_the_application_base_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, tuple[object, ...]] = {}

    class RecordingApp:
        def __init__(self, *args: object) -> None:
            captured["args"] = args

        def mainloop(self) -> None:
            pass

    monkeypatch.setattr(entry_point, "application_base_dir", lambda: tmp_path)
    monkeypatch.setattr(entry_point, "build_view_model", lambda _base: object())
    monkeypatch.setattr(entry_point, "AutoCOCApp", RecordingApp)
    monkeypatch.setattr("sys.argv", ["autococ"])

    entry_point.main()

    assert len(captured["args"]) == 5
    journal = captured["args"][4]
    assert isinstance(journal, ActivityJournal)
    assert journal.log_dir == tmp_path / "logs"


def test_builder_asset_resolution_prefers_the_installed_package_without_using_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_file = tmp_path / "installed" / "autococ" / "__main__.py"
    package_assets = module_file.parent / "assets"
    (package_assets / "templates").mkdir(parents=True)
    (package_assets / "models").mkdir()
    (package_assets / "models" / "deploy_zone.onnx").touch()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    resolver = getattr(entry_point, "resolve_builder_assets_dir", None)

    assert resolver is not None
    assert resolver(module_file=module_file) == package_assets.resolve()


def test_main_diagnose_prints_builder_scene_confidence_and_required_center(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "diagnostics" / "mumu.png"
    monkeypatch.setattr(
        entry_point, "build_diagnostic_view_model", lambda _base: FakeViewModel()
    )
    monkeypatch.setattr(
        "sys.argv", ["autococ", "--diagnose", "--diagnostic-output", str(output)]
    )

    entry_point.main()

    diagnostic = capsys.readouterr().out.strip()
    assert f"screenshot={output.resolve()}" in diagnostic
    assert "scene=home" in diagnostic
    assert "confidence=" in diagnostic
    assert "required_center=(" in diagnostic
    assert "confirmed=true" in diagnostic


def test_main_diagnose_does_not_construct_the_config_backed_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "diagnostics" / "mumu.png"

    def reject_config_backed_dashboard(_base: Path) -> object:
        raise AssertionError("diagnostics must not load or save dashboard configuration")

    monkeypatch.setattr(entry_point, "build_view_model", reject_config_backed_dashboard)
    monkeypatch.setattr(
        entry_point,
        "build_diagnostic_view_model",
        lambda _base: FakeViewModel(),
        raising=False,
    )
    monkeypatch.setattr(
        "sys.argv", ["autococ", "--diagnose", "--diagnostic-output", str(output)]
    )

    entry_point.main()

    assert output.is_file()


def test_main_diagnose_exits_nonzero_after_reporting_an_unconfirmed_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ok, encoded = cv2.imencode(".png", np.zeros((900, 1600, 3), dtype=np.uint8))
    assert ok

    class UnknownViewModel(FakeViewModel):
        def capture_preview(self) -> bytes:
            return encoded.tobytes()

    output = tmp_path / "diagnostics" / "unknown.png"
    monkeypatch.setattr(
        entry_point, "build_diagnostic_view_model", lambda _base: UnknownViewModel()
    )
    monkeypatch.setattr(
        "sys.argv", ["autococ", "--diagnose", "--diagnostic-output", str(output)]
    )

    with pytest.raises(SystemExit) as stopped:
        entry_point.main()

    assert stopped.value.code == 2
    diagnostic = capsys.readouterr().out.strip()
    assert "scene=unknown" in diagnostic
    assert "confidence=0.000" in diagnostic
    assert "required_center=none" in diagnostic
    assert "confirmed=false" in diagnostic


class FakeWidget:
    def __init__(self, *_args: object, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.children: list[FakeWidget] = []

    def bind(self, *_args: object) -> None:
        pass

    def configure(self, **_kwargs: object) -> None:
        pass

    def destroy(self) -> None:
        pass

    def grid(self, **_kwargs: object) -> None:
        pass

    def grid_columnconfigure(self, *_args: object, **_kwargs: object) -> None:
        pass

    def grid_rowconfigure(self, *_args: object, **_kwargs: object) -> None:
        pass

    def pack(self, **_kwargs: object) -> None:
        pass

    def set(self, _value: str) -> None:
        pass

    def winfo_children(self) -> list["FakeWidget"]:
        return self.children


class FakeVariable:
    def __init__(self, value: object) -> None:
        self.value = value

    def get(self) -> object:
        return self.value

    def set(self, value: object) -> None:
        self.value = value


def fake_ctk() -> SimpleNamespace:
    return SimpleNamespace(
        BooleanVar=FakeVariable,
        CTkButton=FakeWidget,
        CTkCheckBox=FakeWidget,
        CTkEntry=FakeWidget,
        CTkFrame=FakeWidget,
        CTkLabel=FakeWidget,
        CTkOptionMenu=FakeWidget,
        CTkScrollableFrame=FakeWidget,
        CTkSegmentedButton=FakeWidget,
        StringVar=FakeVariable,
    )


def test_app_builds_dashboard_sections_without_a_tk_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import autococ.ui.app as app_module

    monkeypatch.setattr(app_module, "ctk", fake_ctk())
    config = SimpleNamespace(
        selected_mode=BotMode.MAIN_VILLAGE,
        main_village=SimpleNamespace(
            min_gold=1,
            min_elixir=2,
            min_dark_elixir=3,
            min_gold_elixir_sum=4,
            max_battles_per_run=1,
        ),
    )
    policy = SimpleNamespace(
        enabled=True,
        after_attacks_enabled=True,
        after_attacks_count=1,
        when_resource_full_enabled=True,
        resource_mode=WallResourceMode.BOTH,
    )
    view_model = SimpleNamespace(config=config, wall_policy_for=lambda _mode: policy)
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=view_model,
            page=FakeWidget(),
            resource_variables={},
            _label_for_mode=AutoCOCApp._label_for_mode,
            _label_for_resource=AutoCOCApp._label_for_resource,
            _build_resource_settings=lambda _parent: None,
            _build_wall_settings=lambda _parent, _mode: None,
            _build_monitor=lambda: None,
            _render_mode_page=lambda: None,
            _connect=AutoCOCApp._connect,
            _capture=AutoCOCApp._capture,
            _mode_changed=AutoCOCApp._mode_changed,
            _save_main_settings=AutoCOCApp._save_main_settings,
            _save_one_battle_only=AutoCOCApp._save_one_battle_only,
            _save_wall_settings=AutoCOCApp._save_wall_settings,
        ),
    )

    AutoCOCApp._build_header(app)
    AutoCOCApp._build_navigation(app)
    AutoCOCApp._build_main_page(app)
    AutoCOCApp._build_resource_settings(app, FakeWidget())
    AutoCOCApp._build_wall_settings(app, FakeWidget(), BotMode.MAIN_VILLAGE)

    assert app.resource_variables["min_gold"].get() == "1"
    assert app.wall_resource.get() == "Cả hai"


def test_app_exposes_verified_mumu_dropdown_and_rescan_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autococ.ui.app as app_module

    labels: list[str] = []

    class RecordingWidget(FakeWidget):
        def __init__(self, *_args: object, **kwargs: object) -> None:
            super().__init__(*_args, **kwargs)
            if isinstance(kwargs.get("text"), str):
                labels.append(cast(str, kwargs["text"]))

    controls = fake_ctk()
    controls.CTkFrame = RecordingWidget
    controls.CTkLabel = RecordingWidget
    controls.CTkEntry = lambda *_args, **_kwargs: pytest.fail(
        "connection settings must not expose a free-text ADB entry"
    )
    monkeypatch.setattr(app_module, "ctk", controls)
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=SimpleNamespace(
                config=SimpleNamespace(manual_adb_endpoint="127.0.0.1:16384")
            ),
            _device_endpoints=(),
            _device_scan=SimpleNamespace(active=False),
            connect_button=FakeWidget(),
            _device_selected=lambda _endpoint: None,
            _start_device_scan=lambda: None,
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )

    AutoCOCApp._build_connection_settings(app, FakeWidget())

    assert app.device_endpoint.get() == "Không tìm thấy MuMu online"
    assert app.device_menu.kwargs["values"] == ["Không tìm thấy MuMu online"]
    assert app.device_menu.kwargs["state"] == "disabled"
    assert app.scan_button.kwargs["text"] == "Quét lại"
    assert any("Thiết bị MuMuPlayer" in label for label in labels)
    assert all("host:port" not in label for label in labels)


def test_monitor_builds_a_read_only_activity_log_and_its_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autococ.ui.app as app_module

    created: list[tuple[str, dict[str, object]]] = []

    class MonitorWidget(FakeWidget):
        def __init__(self, kind: str, *_args: object, **kwargs: object) -> None:
            super().__init__()
            self.kind = kind
            self.kwargs = kwargs
            self.contents = ""
            self.configurations: list[dict[str, object]] = []
            created.append((kind, kwargs))

        def configure(self, **kwargs: object) -> None:
            self.configurations.append(kwargs)

        def delete(self, _start: str, _end: str) -> None:
            self.contents = ""

        def insert(self, _position: str, text: str) -> None:
            self.contents += text

        def see(self, _position: str) -> None:
            pass

    controls = SimpleNamespace(
        CTkFrame=lambda *args, **kwargs: MonitorWidget("frame", *args, **kwargs),
        CTkLabel=lambda *args, **kwargs: MonitorWidget("label", *args, **kwargs),
        CTkButton=lambda *args, **kwargs: MonitorWidget("button", *args, **kwargs),
        CTkScrollableFrame=lambda *args, **kwargs: MonitorWidget(
            "scrollable", *args, **kwargs
        ),
        CTkTextbox=lambda *args, **kwargs: MonitorWidget("textbox", *args, **kwargs),
        StringVar=FakeVariable,
    )
    monkeypatch.setattr(app_module, "ctk", controls)
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            page=FakeWidget(),
            view_model=SimpleNamespace(
                config=SimpleNamespace(selected_mode=BotMode.CLAN_GAMES)
            ),
            _activity_lines=deque(("restored line",), maxlen=500),
            session_loot={"gold": 0, "elixir": 0, "dark_elixir": 0},
            _capture=lambda: None,
            _clear_activity_display=lambda: None,
            _open_log_directory=lambda: None,
            _label_for_mode=AutoCOCApp._label_for_mode,
            _mode_message=AutoCOCApp._mode_message,
            _build_connection_settings=lambda _parent: None,
            _build_monitor=lambda: AutoCOCApp._build_monitor(app),
        ),
    )

    AutoCOCApp._render_mode_page(app)

    labels = [
        kwargs["text"]
        for kind, kwargs in created
        if kind == "label" and "text" in kwargs
    ]
    assert all(
        label in labels
        for label in ("Giám sát", "Kết nối MuMuPlayer để xem màn hình", "Nhật ký hoạt động")
    )
    assert len([kind for kind, _kwargs in created if kind == "textbox"]) == 1
    assert app.activity_textbox.configurations[-1] == {"state": "disabled"}
    assert [kwargs["text"] for kind, kwargs in created if kind == "button"] == [
        "Chụp màn hình",
        "Xóa hiển thị",
        "Mở thư mục log",
    ]
    assert app.activity_textbox.contents == "restored line"


def test_open_log_directory_creates_and_opens_the_journal_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autococ.ui.app as app_module

    opened: list[Path] = []
    monkeypatch.setattr(app_module.os, "startfile", opened.append)
    journal = SimpleNamespace(log_dir=tmp_path / "logs")
    app = cast(AutoCOCApp, SimpleNamespace(activity_journal=journal))

    AutoCOCApp._open_log_directory(app)

    assert journal.log_dir.is_dir()
    assert opened == [journal.log_dir]


def test_open_log_directory_reports_os_errors_without_changing_bot_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autococ.ui.app as app_module

    errors: list[tuple[str, str]] = []
    def fail_to_open(_path: Path) -> None:
        raise OSError("blocked")

    monkeypatch.setattr(app_module.os, "startfile", fail_to_open)
    monkeypatch.setattr(
        app_module.messagebox,
        "showerror",
        lambda title, detail: errors.append((title, detail)),
    )
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            activity_journal=SimpleNamespace(log_dir=tmp_path / "logs"),
            _bot_state=BotState.ERROR,
        ),
    )

    AutoCOCApp._open_log_directory(app)

    assert errors == [("Mở thư mục log thất bại", "blocked")]
    assert app._bot_state is BotState.ERROR


def test_app_connects_the_current_dropdown_endpoint() -> None:
    connected: list[str] = []
    candidate = DeviceCandidate("127.0.0.1:16384", True, "process")
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=SimpleNamespace(
                candidate_for_endpoint=lambda endpoint: (
                    candidate if endpoint == candidate.endpoint else pytest.fail(endpoint)
                ),
                connect_selected=lambda candidate: connected.append(candidate.endpoint),
            ),
            device_endpoint=SimpleNamespace(get=lambda: "127.0.0.1:16384"),
        ),
    )

    AutoCOCApp._connect(app)

    assert connected == ["127.0.0.1:16384"]


def test_diagnostics_requires_a_discovered_device(tmp_path: Path) -> None:
    class EmptyViewModel:
        def refresh_devices(self) -> list[DeviceCandidate]:
            return []

    with pytest.raises(RuntimeError, match="Không tìm thấy thiết bị MuMuPlayer"):
        run_diagnostics(EmptyViewModel(), tmp_path / "mumu.png")
