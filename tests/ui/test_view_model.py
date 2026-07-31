from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from typing import cast

import pytest

from autococ.adb.runner import CommandResult
from autococ.adb.session import DeviceSession
from autococ.config.models import AppConfig
from autococ.config.store import ConfigStore
from autococ.controller import BotController, CancellationToken
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate
from autococ.events import BotEvent, BotState, EventBus
from autococ.ui.app import AutoCOCApp
from autococ.ui.device_scan import DeviceScanCoordinator, DeviceScanResult
from autococ.ui.view_model import DashboardViewModel


class FakeSession:
    serial = "127.0.0.1:7555"

    def __init__(self) -> None:
        self.revoked = False

    def screen_size(self) -> object:
        return SimpleNamespace(width=1600, height=900)

    def capture_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfixture"

    def revoke_input(self) -> None:
        self.revoked = True


class FakeAdapter:
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        return [DeviceCandidate("127.0.0.1:7555", True, "adb")]

    def discover_online(
        self,
        preferred_endpoint: str | None = None,
    ) -> list[DeviceCandidate]:
        del preferred_endpoint
        return [
            DeviceCandidate("127.0.0.1:7555", True, "process"),
            DeviceCandidate("127.0.0.1:16384", True, "process"),
        ]

    def mumu_endpoints(self) -> set[str]:
        return {"127.0.0.1:7555"}

    def connect(self, candidate: DeviceCandidate) -> FakeSession:
        return FakeSession()


class RecordingWidget:
    def __init__(self) -> None:
        self.configurations: list[dict[str, object]] = []

    def configure(self, **values: object) -> None:
        self.configurations.append(values)


class RecordingActivityBox(RecordingWidget):
    def __init__(self) -> None:
        super().__init__()
        self.contents = ""
        self.positions: list[str] = []

    def delete(self, _start: str, _end: str) -> None:
        self.contents = ""

    def insert(self, _position: str, text: str) -> None:
        self.contents += text

    def see(self, position: str) -> None:
        self.positions.append(position)


class RecordingJournal:
    def __init__(self, lines: tuple[str, ...]) -> None:
        self.lines = lines
        self.batches: list[tuple[BotEvent, ...]] = []

    def record(self, events: Iterable[BotEvent]) -> tuple[str, ...]:
        batch = tuple(events)
        self.batches.append(batch)
        return self.lines


class SignalingDeviceScanCoordinator(DeviceScanCoordinator):
    def __init__(
        self,
        scan: Callable[[], list[DeviceCandidate]],
        done: Event,
    ) -> None:
        super().__init__(scan)
        self.done = done

    def _run(self, generation: int) -> None:
        try:
            super()._run(generation)
        finally:
            self.done.set()


class BlockingInputRunner:
    def __init__(self) -> None:
        self.input_started = Event()
        self.release_input = Event()
        self.input_calls: list[str] = []

    def wm_size(self, serial: str, timeout: float = 10) -> CommandResult:
        del serial, timeout
        return CommandResult(0, "Physical size: 1600x900\n", "")

    def screencap(self, serial: str, timeout: float = 10) -> bytes:
        del serial, timeout
        return b"\x89PNG\r\n\x1a\nfixture"

    def tap(self, serial: str, x: int, y: int) -> None:
        del serial, x, y
        self.input_calls.append("tap")

    def swipe(
        self,
        serial: str,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int,
    ) -> None:
        del serial, start_x, start_y, end_x, end_y, duration_ms
        self.input_calls.append("swipe")

    def press_back(self, serial: str) -> None:
        del serial
        self.input_started.set()
        assert self.release_input.wait(timeout=1)
        self.input_calls.append("press_back")

    def launch_clash_of_clans(self, serial: str) -> None:
        del serial
        self.input_calls.append("launch_clash_of_clans")


class QueuedScanCoordinator:
    def __init__(self, results: list[DeviceScanResult]) -> None:
        self.results = results
        self.active = False

    def start(self) -> bool:
        if self.active or not self.results:
            return False
        self.active = True
        return True

    def poll(self) -> DeviceScanResult | None:
        if not self.active:
            return None
        self.active = False
        return self.results.pop(0)

    def close(self) -> None:
        self.active = False


def scan_app(
    view_model: DashboardViewModel,
    coordinator: QueuedScanCoordinator,
) -> tuple[AutoCOCApp, list[str]]:
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=("127.0.0.1:7555",),
            _device_scan=coordinator,
            _scan_is_interactive=False,
            view_model=view_model,
            device_menu=RecordingWidget(),
            connect_button=RecordingWidget(),
            scan_button=RecordingWidget(),
            device_endpoint=SimpleNamespace(
                get=lambda: "127.0.0.1:7555",
                set=lambda value: selected_values.append(value),
            ),
            _apply_device_scan_result=lambda result: (
                AutoCOCApp._apply_device_scan_result(app, result)
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )
    return app, selected_values


def test_view_model_connects_and_exposes_device_state(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "app.json")
    view_model = DashboardViewModel(store, FakeAdapter())

    candidates = view_model.refresh_devices()
    view_model.connect_selected(candidates[0])

    assert view_model.status == "Đã kết nối"
    assert view_model.endpoint == "127.0.0.1:7555"
    assert view_model.resolution == "1600 × 900"
    assert view_model.capture_preview().startswith(b"\x89PNG")
    assert store.load() == AppConfig()


def test_replacing_a_connected_session_revokes_the_worker_owned_session(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_devices()[0]
    view_model.connect_selected(candidate)
    previous = view_model.connected_session
    assert isinstance(previous, FakeSession)

    view_model.connect_selected(candidate)

    assert previous.revoked is True
    assert view_model.connected_session is not previous


def test_lost_verified_endpoint_clears_session_disarms_live_input_and_blocks_start(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    view_model.set_allow_live_input(True)

    assert view_model.has_verified_session is True
    session = view_model.connected_session
    assert isinstance(session, FakeSession)

    view_model.apply_online_devices([], current_endpoint=None)
    app = cast(AutoCOCApp, SimpleNamespace(view_model=view_model))

    assert view_model.connected_session is None
    assert view_model.has_verified_session is False
    assert view_model.config.allow_live_input is False
    assert view_model.store.load().allow_live_input is False
    assert view_model.session_revoked is True
    assert session.revoked is True
    assert AutoCOCApp._can_start(app) is False


def test_scan_revocation_stops_active_worker_before_its_next_checkpoint(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    view_model.set_allow_live_input(True)
    events = EventBus()
    controller = BotController(events)
    waiting = Event()
    checkpoint = Event()
    actions: list[str] = []

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        waiting.set()
        assert checkpoint.wait(timeout=1)
        token.checkpoint()
        actions.append("input")

    controller.start(BotMode.MAIN_VILLAGE, worker)
    assert waiting.wait(timeout=1)
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(candidate.endpoint,),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            controller=controller,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: candidate.endpoint,
                set=lambda _value: None,
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(app, DeviceScanResult(generation=1))
    checkpoint.set()
    controller.join(timeout=1)

    assert controller.state is BotState.IDLE
    assert actions == []


def test_heartbeat_reverifies_process_and_revokes_lost_active_session(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    view_model.set_allow_live_input(True)
    session = view_model.connected_session
    assert isinstance(session, FakeSession)

    events = EventBus()
    controller = BotController(events)
    worker_waiting = Event()
    worker_checkpoint = Event()
    actions: list[str] = []

    def worker(_mode: BotMode, token: CancellationToken) -> None:
        worker_waiting.set()
        assert worker_checkpoint.wait(timeout=1)
        token.checkpoint()
        actions.append("input")

    controller.start(BotMode.MAIN_VILLAGE, worker)
    assert worker_waiting.wait(timeout=1)

    scan_started = Event()
    release_scan = Event()
    scan_done = Event()
    scan_calls: list[int] = []

    def scan() -> list[DeviceCandidate]:
        scan_calls.append(get_ident())
        scan_started.set()
        assert release_scan.wait(timeout=1)
        return []

    coordinator = SignalingDeviceScanCoordinator(scan, scan_done)
    scheduled: list[tuple[int, object]] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(candidate.endpoint,),
            _device_scan=coordinator,
            _scan_after_id=None,
            _scan_is_interactive=True,
            view_model=view_model,
            controller=controller,
            device_menu=RecordingWidget(),
            connect_button=RecordingWidget(),
            scan_button=RecordingWidget(),
            device_endpoint=SimpleNamespace(
                get=lambda: candidate.endpoint,
                set=lambda _value: None,
            ),
            after=lambda delay, callback: scheduled.append((delay, callback))
            or "scan-heartbeat-1",
            _start_device_scan=lambda *, interactive=True: (
                AutoCOCApp._start_device_scan(app, interactive=interactive)
            ),
            _poll_device_scan=lambda: AutoCOCApp._poll_device_scan(app),
            _apply_device_scan_result=lambda result: AutoCOCApp._apply_device_scan_result(
                app, result
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
            _schedule_device_scan_heartbeat=lambda: (
                AutoCOCApp._schedule_device_scan_heartbeat(app)
            ),
            _device_scan_heartbeat=lambda: AutoCOCApp._device_scan_heartbeat(app),
            _stop_requested=False,
        ),
    )

    AutoCOCApp._device_scan_heartbeat(app)
    assert scan_started.wait(timeout=1)
    assert scan_calls == [scan_calls[0]]
    assert scan_calls[0] != get_ident()
    assert scheduled == [(5000, app._device_scan_heartbeat)]
    assert app._scan_is_interactive is False

    AutoCOCApp._start_device_scan(app)
    assert len(scan_calls) == 1

    release_scan.set()
    assert scan_done.wait(timeout=1)
    AutoCOCApp._poll_device_scan(app)
    worker_checkpoint.set()
    controller.join(timeout=1)

    assert session.revoked is True
    assert view_model.connected_session is None
    assert view_model.config.allow_live_input is False
    assert view_model.session_revoked is True
    assert controller.state is BotState.IDLE
    assert actions == []


def test_heartbeat_loss_handles_inflight_input_and_clears_session(
    tmp_path: Path,
) -> None:
    runner = BlockingInputRunner()
    session = DeviceSession(runner, "127.0.0.1:7555")

    class SessionAdapter(FakeAdapter):
        def connect(self, candidate: DeviceCandidate) -> DeviceSession:
            del candidate
            return session

    view_model = DashboardViewModel(
        ConfigStore(tmp_path / "app.json"),
        SessionAdapter(),
    )
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    view_model.set_allow_live_input(True)
    input_errors: list[BaseException] = []
    stopped = Event()
    resumed = Event()
    resumed.set()
    token = CancellationToken(stopped, resumed)

    def dispatch() -> None:
        try:
            session.press_back(token)
        except BaseException as exc:
            input_errors.append(exc)

    input_thread = Thread(target=dispatch)
    input_thread.start()
    assert runner.input_started.wait(timeout=1)

    controller = SimpleNamespace(stops=0)

    def stop() -> bool:
        controller.stops += 1
        return True

    controller.stop = stop
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(candidate.endpoint,),
            _device_scan=SimpleNamespace(active=False),
            _scan_is_interactive=False,
            view_model=view_model,
            controller=controller,
            device_menu=RecordingWidget(),
            connect_button=RecordingWidget(),
            scan_button=RecordingWidget(),
            device_endpoint=SimpleNamespace(
                get=lambda: candidate.endpoint,
                set=lambda _value: None,
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
            _stop_requested=False,
        ),
    )

    scan_errors: list[BaseException] = []

    def apply_lost_scan() -> None:
        try:
            AutoCOCApp._apply_device_scan_result(
                app,
                DeviceScanResult(generation=2),
            )
        except BaseException as exc:
            scan_errors.append(exc)

    scan_thread = Thread(target=apply_lost_scan)
    try:
        scan_thread.start()
    finally:
        runner.release_input.set()
        input_thread.join(timeout=1)
        scan_thread.join(timeout=1)

    assert input_thread.is_alive() is False
    assert scan_thread.is_alive() is False
    assert input_errors == []
    assert scan_errors == []
    assert runner.input_calls == ["press_back"]
    assert view_model.connected_session is None
    assert view_model.config.allow_live_input is False
    assert controller.stops == 1
    with pytest.raises(RuntimeError, match="revoked"):
        session.launch_clash_of_clans(token)


def test_non_revoking_scan_does_not_stop_an_active_controller(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    controller = SimpleNamespace(stops=0)
    controller.stop = lambda: setattr(controller, "stops", controller.stops + 1)
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(candidate.endpoint,),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            controller=controller,
            device_menu=RecordingWidget(),
            connect_button=RecordingWidget(),
            scan_button=RecordingWidget(),
            device_endpoint=SimpleNamespace(
                get=lambda: candidate.endpoint,
                set=lambda _value: None,
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(
        app,
        DeviceScanResult(generation=1, candidates=(candidate,)),
    )

    assert controller.stops == 0
    assert view_model.session_revoked is False
    assert view_model.connected_session is not None


def test_idle_revocation_does_not_latch_stop_and_allows_rearm(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidate = view_model.refresh_online_devices()[0]
    view_model.apply_online_devices([candidate], current_endpoint=candidate.endpoint)
    view_model.connect_selected(candidate)
    old_session = view_model.connected_session
    assert isinstance(old_session, FakeSession)
    view_model.set_allow_live_input(True)
    controller = BotController(EventBus())
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(candidate.endpoint,),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            controller=controller,
            device_menu=RecordingWidget(),
            connect_button=RecordingWidget(),
            scan_button=RecordingWidget(),
            start_button=RecordingWidget(),
            pause_button=RecordingWidget(),
            stop_button=RecordingWidget(),
            _bot_state=BotState.IDLE,
            _start_requested=False,
            _stop_requested=False,
            device_endpoint=SimpleNamespace(
                get=lambda: candidate.endpoint,
                set=lambda _value: None,
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(app, DeviceScanResult(generation=1))
    assert app._stop_requested is False
    assert old_session.revoked is True

    AutoCOCApp._apply_device_scan_result(
        app,
        DeviceScanResult(generation=2, candidates=(candidate,)),
    )
    view_model.connect_selected(candidate)
    new_session = view_model.connected_session
    assert isinstance(new_session, FakeSession)
    assert new_session is not old_session
    assert new_session.revoked is False
    view_model.set_allow_live_input(True)
    AutoCOCApp._sync_runtime_controls(app)

    assert app.start_button.configurations[-1] == {"state": "normal"}


def test_view_model_passes_manual_endpoint_to_discovery(tmp_path: Path) -> None:
    observed: list[str | None] = []

    class RecordingAdapter(FakeAdapter):
        def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
            observed.append(manual_endpoint)
            return super().discover(manual_endpoint)

    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), RecordingAdapter())
    view_model.config.manual_adb_endpoint = "127.0.0.1:16384"

    view_model.refresh_devices()

    assert observed == ["127.0.0.1:16384"]


def test_view_model_saves_normalized_manual_adb_endpoint_fallback(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    view_model.set_manual_adb_endpoint("  127.0.0.1:16384  ")

    assert view_model.config.manual_adb_endpoint == "127.0.0.1:16384"
    assert view_model.store.load().manual_adb_endpoint == "127.0.0.1:16384"

    view_model.set_manual_adb_endpoint("   ")

    assert view_model.config.manual_adb_endpoint is None
    assert view_model.store.load().manual_adb_endpoint is None


def test_view_model_preserves_current_online_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidates = view_model.refresh_online_devices()

    selected = view_model.apply_online_devices(
        candidates,
        current_endpoint="127.0.0.1:16384",
    )

    assert selected == "127.0.0.1:16384"
    assert view_model.config.manual_adb_endpoint == "127.0.0.1:16384"
    assert view_model.candidate_for_endpoint(selected).endpoint == selected


def test_view_model_prefers_persisted_endpoint_then_first_result(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "app.json")
    view_model = DashboardViewModel(store, FakeAdapter())
    view_model.set_manual_adb_endpoint("127.0.0.1:16384")
    candidates = view_model.refresh_online_devices()

    assert view_model.apply_online_devices(candidates, current_endpoint=None) == (
        "127.0.0.1:16384"
    )

    selected = view_model.apply_online_devices(
        [DeviceCandidate("127.0.0.1:7555", True, "process")],
        current_endpoint="127.0.0.1:16384",
    )

    assert selected == "127.0.0.1:7555"
    assert store.load().manual_adb_endpoint == "127.0.0.1:7555"


def test_view_model_empty_scan_keeps_preference_but_has_no_candidate(
    tmp_path: Path,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    view_model.set_manual_adb_endpoint("127.0.0.1:7555")

    assert view_model.apply_online_devices([], current_endpoint=None) is None
    assert view_model.config.manual_adb_endpoint == "127.0.0.1:7555"

    with pytest.raises(RuntimeError, match="không còn online"):
        view_model.candidate_for_endpoint("127.0.0.1:7555")


def test_view_model_saves_each_village_wall_policy_independently(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    view_model.set_mode(BotMode.BUILDER_BASE)
    view_model.update_wall_policy(
        BotMode.BUILDER_BASE,
        enabled=False,
        after_attacks_enabled=True,
        after_attacks_count=3,
        when_resource_full_enabled=False,
        resource_mode=WallResourceMode.GOLD,
    )

    saved = view_model.store.load()
    assert saved.selected_mode is BotMode.BUILDER_BASE
    assert saved.builder_base.wall.enabled is False
    assert saved.builder_base.wall.after_attacks_count == 3
    assert saved.builder_base.wall.resource_mode is WallResourceMode.GOLD
    assert saved.main_village.wall.enabled is True
    assert saved.main_village.wall.resource_mode is WallResourceMode.BOTH


def test_view_model_rejects_wall_settings_for_clan_games(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    with pytest.raises(ValueError, match="Làng chính hoặc Làng đêm"):
        view_model.update_wall_policy(
            BotMode.CLAN_GAMES,
            enabled=True,
            after_attacks_enabled=True,
            after_attacks_count=1,
            when_resource_full_enabled=True,
            resource_mode=WallResourceMode.BOTH,
        )


def test_invalid_main_resource_update_leaves_config_and_store_unchanged(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    before = view_model.config.model_copy(deep=True)

    with pytest.raises(ValueError):
        view_model.update_main_resources(
            min_gold=600_000,
            min_elixir=600_000,
            min_dark_elixir=200,
            min_gold_elixir_sum=-1,
        )

    assert view_model.config == before
    assert view_model.store.load() == before


def test_view_model_persists_zero_run_limit_for_continuous_main_village(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    view_model.set_max_battles_per_run(0)

    assert view_model.config.main_village.max_battles_per_run == 0
    assert view_model.store.load().main_village.max_battles_per_run == 0


def test_view_model_persists_builder_runtime_settings(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    view_model.update_builder_base_settings(
        two_stage_enabled=False,
        ability_first_delay_s=12.5,
        ability_interval_s=20.0,
        ability_max_uses=4,
        max_battles_per_run=3,
    )

    assert view_model.config.builder_base.two_stage_enabled is False
    assert view_model.config.builder_base.ability_first_delay_s == 12.5
    assert view_model.config.builder_base.ability_interval_s == 20.0
    assert view_model.config.builder_base.ability_max_uses == 4
    assert view_model.config.builder_base.max_battles_per_run == 3
    assert view_model.store.load().builder_base == view_model.config.builder_base


@pytest.mark.parametrize(
    "updates",
    [
        {"ability_first_delay_s": 0.5},
        {"ability_interval_s": 61.0},
        {"ability_max_uses": 13},
        {"max_battles_per_run": -1},
    ],
)
def test_invalid_builder_update_leaves_config_and_store_unchanged(
    tmp_path: Path, updates: dict[str, float | int]
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    before = view_model.config.model_copy(deep=True)

    with pytest.raises(ValueError):
        view_model.update_builder_base_settings(
            **{
                "two_stage_enabled": False,
                "ability_first_delay_s": 10.0,
                "ability_interval_s": 15.0,
                "ability_max_uses": 8,
                "max_battles_per_run": 1,
                **updates,
            }
        )

    assert view_model.config == before
    assert view_model.store.load() == before


@pytest.mark.parametrize("mode", [BotMode.MAIN_VILLAGE, BotMode.BUILDER_BASE])
def test_invalid_wall_update_leaves_both_villages_and_store_unchanged(
    tmp_path: Path, mode: BotMode
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    before = view_model.config.model_copy(deep=True)

    with pytest.raises(ValueError):
        view_model.update_wall_policy(
            mode,
            enabled=False,
            after_attacks_enabled=False,
            after_attacks_count=0,
            when_resource_full_enabled=False,
            resource_mode=WallResourceMode.GOLD,
        )

    assert view_model.config == before
    assert view_model.store.load() == before


def test_app_polls_events_without_creating_a_tk_window() -> None:
    events = EventBus()
    events.publish(BotEvent(state=BotState.RUNNING, message="Đang tấn công"))
    configured: list[str] = []
    scheduled: list[tuple[int, object]] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            endpoint_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            resolution_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            event_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            after=lambda delay, callback: scheduled.append((delay, callback)),
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert configured == [
        "MuMu: Đã kết nối",
        "127.0.0.1:7555",
        "1600 × 900",
        "Bot: Đang tấn công",
    ]
    assert scheduled == [(250, AutoCOCApp._refresh_status)]


def test_one_battle_only_persists_one_or_zero(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())

    view_model.set_one_battle_only(True)
    assert view_model.config.main_village.max_battles_per_run == 1
    assert view_model.store.load().main_village.max_battles_per_run == 1

    view_model.set_one_battle_only(False)
    assert view_model.config.main_village.max_battles_per_run == 0
    assert view_model.store.load().main_village.max_battles_per_run == 0


def test_app_event_drain_resets_and_displays_transient_session_loot() -> None:
    events = EventBus()

    class Variable:
        def __init__(self, value: str) -> None:
            self.value = value

        def set(self, value: str) -> None:
            self.value = value

    totals = {name: Variable("9.999") for name in ("gold", "elixir", "dark_elixir")}
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            session_loot={"gold": 9_999, "elixir": 9_999, "dark_elixir": 9_999},
            session_loot_variables=totals,
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda **_kwargs: None),
            endpoint_label=SimpleNamespace(configure=lambda **_kwargs: None),
            resolution_label=SimpleNamespace(configure=lambda **_kwargs: None),
            event_label=SimpleNamespace(configure=lambda **_kwargs: None),
            after=lambda _delay, _callback: None,
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    events.publish(
        BotEvent(
            state=BotState.RUNNING,
            message="Main Village run_started",
            details={"phase": "run_started", "one_battle": False},
        )
    )
    AutoCOCApp._refresh_status(app)
    assert {name: item.value for name, item in totals.items()} == {
        "gold": "0",
        "elixir": "0",
        "dark_elixir": "0",
    }
    assert app.session_loot == {"gold": 0, "elixir": 0, "dark_elixir": 0}

    events.publish(
        BotEvent(
            state=BotState.RUNNING,
            message="Main Village session_loot_updated",
            details={
                "phase": "session_loot_updated",
                "gold": 1_234_567,
                "elixir": 98_765,
                "dark_elixir": 432,
                "completed_battles": 2,
            },
        )
    )
    AutoCOCApp._refresh_status(app)

    assert {name: item.value for name, item in totals.items()} == {
        "gold": "1.234.567",
        "elixir": "98.765",
        "dark_elixir": "432",
    }
    assert app.session_loot == {
        "gold": 1_234_567,
        "elixir": 98_765,
        "dark_elixir": 432,
    }


def test_session_loot_survives_mode_page_rebuild_until_run_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autococ.ui.app as app_module

    class Variable:
        def __init__(self, value: object) -> None:
            self.value = value

        def get(self) -> object:
            return self.value

        def set(self, value: object) -> None:
            self.value = value

    class Widget:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.contents = ""

        def configure(self, **_kwargs: object) -> None:
            pass

        def delete(self, _start: str, _end: str) -> None:
            self.contents = ""

        def destroy(self) -> None:
            pass

        def grid(self, **_kwargs: object) -> None:
            pass

        def grid_columnconfigure(self, *_args: object, **_kwargs: object) -> None:
            pass

        def grid_rowconfigure(self, *_args: object, **_kwargs: object) -> None:
            pass

        def insert(self, _position: str, text: str) -> None:
            self.contents += text

        def pack(self, **_kwargs: object) -> None:
            pass

        def see(self, _position: str) -> None:
            pass

        def winfo_children(self) -> list["Widget"]:
            return []

    controls = SimpleNamespace(
        CTkButton=Widget,
        CTkFrame=Widget,
        CTkLabel=Widget,
        CTkScrollableFrame=Widget,
        CTkTextbox=Widget,
        StringVar=Variable,
    )
    monkeypatch.setattr(app_module, "ctk", controls)
    config = SimpleNamespace(selected_mode=BotMode.MAIN_VILLAGE)
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            page=Widget(),
            view_model=SimpleNamespace(config=config),
            _activity_lines=deque(maxlen=500),
            session_loot={"gold": 0, "elixir": 0, "dark_elixir": 0},
            session_loot_variables={},
            _capture=lambda: None,
            _clear_activity_display=lambda: None,
            _open_log_directory=lambda: None,
            _label_for_mode=AutoCOCApp._label_for_mode,
            _mode_message=AutoCOCApp._mode_message,
            _build_connection_settings=lambda _parent: None,
            _build_resource_settings=lambda _parent: None,
            _build_builder_base_settings=lambda _parent: None,
            _build_wall_settings=lambda _parent, _mode: None,
            _build_monitor=lambda: AutoCOCApp._build_monitor(app),
        ),
    )

    AutoCOCApp._render_mode_page(app)
    AutoCOCApp._apply_session_loot_event(
        app,
        BotEvent(
            state=BotState.RUNNING,
            message="Main Village session_loot_updated",
            details={
                "phase": "session_loot_updated",
                "gold": 1_234,
                "elixir": 5_678,
                "dark_elixir": 90,
                "completed_battles": 1,
            },
        ),
    )
    assert app.session_loot == {"gold": 1_234, "elixir": 5_678, "dark_elixir": 90}

    config.selected_mode = BotMode.CLAN_GAMES
    AutoCOCApp._render_mode_page(app)
    config.selected_mode = BotMode.MAIN_VILLAGE
    AutoCOCApp._render_mode_page(app)

    assert {name: variable.get() for name, variable in app.session_loot_variables.items()} == {
        "gold": "1.234",
        "elixir": "5.678",
        "dark_elixir": "90",
    }

    AutoCOCApp._apply_session_loot_event(
        app,
        BotEvent(
            state=BotState.RUNNING,
            message="Main Village run_started",
            details={"phase": "run_started", "one_battle": False},
        ),
    )
    config.selected_mode = BotMode.CLAN_GAMES
    AutoCOCApp._render_mode_page(app)
    config.selected_mode = BotMode.MAIN_VILLAGE
    AutoCOCApp._render_mode_page(app)

    assert app.session_loot == {"gold": 0, "elixir": 0, "dark_elixir": 0}
    assert {name: variable.get() for name, variable in app.session_loot_variables.items()} == {
        "gold": "0",
        "elixir": "0",
        "dark_elixir": "0",
    }


def test_app_refresh_bounds_displayed_event_message_without_mutating_event() -> None:
    message = "x" * 41
    event = BotEvent(state=BotState.ERROR, message=message)
    events = EventBus()
    events.publish(event)
    configured: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda **_kwargs: None),
            endpoint_label=SimpleNamespace(configure=lambda **_kwargs: None),
            resolution_label=SimpleNamespace(configure=lambda **_kwargs: None),
            event_label=SimpleNamespace(
                configure=lambda *, text: configured.append(text)
            ),
            after=lambda _delay, _callback: None,
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert configured == ["Bot: " + ("x" * 39) + "…"]
    assert event.message == message


def test_app_polls_a_bounded_event_batch() -> None:
    events = EventBus()
    for number in range(26):
        events.publish(BotEvent(state=BotState.RUNNING, message=f"Sự kiện {number}"))
    configured: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            endpoint_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            resolution_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            event_label=SimpleNamespace(configure=lambda *, text: configured.append(text)),
            after=lambda _delay, _callback: None,
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert configured[-1] == "Bot: Sự kiện 24"
    assert [event.message for event in events.drain()] == ["Sự kiện 25"]


def test_event_drain_records_and_displays_every_event_in_the_bounded_batch() -> None:
    events = EventBus()
    batch = tuple(
        BotEvent(state=BotState.RUNNING, message=f"event {number}")
        for number in range(25)
    )
    for event in (*batch, BotEvent(state=BotState.IDLE, message="event 25")):
        events.publish(event)
    journal = RecordingJournal(tuple(f"line {number}" for number in range(25)))
    activity_box = RecordingActivityBox()
    header = RecordingWidget()
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            _bot_state=BotState.IDLE,
            _start_requested=False,
            _stop_requested=False,
            event_bus=events,
            activity_journal=journal,
            _activity_lines=deque(maxlen=500),
            activity_textbox=activity_box,
            view_model=SimpleNamespace(
                status="connected",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
                config=SimpleNamespace(
                    selected_mode=BotMode.MAIN_VILLAGE,
                    allow_live_input=False,
                ),
                has_verified_session=False,
            ),
            status_label=RecordingWidget(),
            endpoint_label=RecordingWidget(),
            resolution_label=RecordingWidget(),
            event_label=header,
            start_button=RecordingWidget(),
            pause_button=RecordingWidget(),
            stop_button=RecordingWidget(),
            _poll_device_scan=lambda: None,
            _schedule_refresh=lambda: None,
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert journal.batches == [batch]
    assert tuple(app._activity_lines) == tuple(f"line {number}" for number in range(25))
    assert activity_box.contents == "\n".join(app._activity_lines)
    assert activity_box.positions == ["end"]
    assert header.configurations[-1] == {"text": "Bot: event 24"}
    assert [event.message for event in events.drain()] == ["event 25"]


def test_activity_display_keeps_the_newest_500_lines() -> None:
    activity_box = RecordingActivityBox()
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _activity_lines=deque(maxlen=500),
            activity_textbox=activity_box,
        ),
    )

    AutoCOCApp._append_activity_lines(app, (f"line {number}" for number in range(501)))

    assert tuple(app._activity_lines) == tuple(f"line {number}" for number in range(1, 501))
    assert activity_box.contents.startswith("line 1\n")
    assert activity_box.contents.endswith("line 500")


def test_clearing_activity_display_does_not_record_or_change_bot_state() -> None:
    journal = RecordingJournal(("unexpected",))
    activity_box = RecordingActivityBox()
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            activity_journal=journal,
            _activity_lines=deque(("line one", "line two"), maxlen=500),
            activity_textbox=activity_box,
            _bot_state=BotState.ERROR,
        ),
    )

    AutoCOCApp._clear_activity_display(app)

    assert tuple(app._activity_lines) == ()
    assert activity_box.contents == ""
    assert journal.batches == []
    assert app._bot_state is BotState.ERROR


def test_journal_warning_is_displayed_without_changing_the_selected_bot_state() -> None:
    events = EventBus()
    events.publish(BotEvent(state=BotState.PAUSED, message="Paused"))
    journal = RecordingJournal(("line", "Cảnh báo nhật ký hoạt động: disk full"))
    activity_box = RecordingActivityBox()
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _bot_state=BotState.PAUSED,
            _start_requested=False,
            _stop_requested=False,
            event_bus=events,
            activity_journal=journal,
            _activity_lines=deque(maxlen=500),
            activity_textbox=activity_box,
            view_model=SimpleNamespace(
                status="connected",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
                config=SimpleNamespace(
                    selected_mode=BotMode.MAIN_VILLAGE,
                    allow_live_input=False,
                ),
                has_verified_session=False,
            ),
            status_label=RecordingWidget(),
            endpoint_label=RecordingWidget(),
            resolution_label=RecordingWidget(),
            event_label=RecordingWidget(),
            start_button=RecordingWidget(),
            pause_button=RecordingWidget(),
            stop_button=RecordingWidget(),
            _poll_device_scan=lambda: None,
            _schedule_refresh=lambda: None,
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert tuple(app._activity_lines) == journal.lines
    assert app._bot_state is BotState.PAUSED


def test_app_poll_uses_stop_recovery_after_an_error_in_the_same_tick() -> None:
    events = EventBus()
    events.publish(BotEvent(state=BotState.ERROR, message="Worker failed"))
    events.publish(BotEvent(state=BotState.IDLE, message="Stopped"))
    configured: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda **_kwargs: None),
            endpoint_label=SimpleNamespace(configure=lambda **_kwargs: None),
            resolution_label=SimpleNamespace(configure=lambda **_kwargs: None),
            event_label=SimpleNamespace(
                configure=lambda *, text: configured.append(text)
            ),
            after=lambda _delay, _callback: None,
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert app._bot_state is BotState.IDLE
    assert configured == ["Bot: Stopped"]


def test_app_poll_preserves_error_over_an_unrelated_later_event() -> None:
    events = EventBus()
    events.publish(BotEvent(state=BotState.ERROR, message="Worker failed"))
    events.publish(BotEvent(state=BotState.IDLE, message="Completed"))
    configured: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            event_bus=events,
            activity_journal=RecordingJournal(()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            view_model=SimpleNamespace(
                status="Đã kết nối",
                endpoint="127.0.0.1:7555",
                resolution="1600 × 900",
            ),
            status_label=SimpleNamespace(configure=lambda **_kwargs: None),
            endpoint_label=SimpleNamespace(configure=lambda **_kwargs: None),
            resolution_label=SimpleNamespace(configure=lambda **_kwargs: None),
            event_label=SimpleNamespace(
                configure=lambda *, text: configured.append(text)
            ),
            after=lambda _delay, _callback: None,
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert app._bot_state is BotState.ERROR
    assert configured == ["Bot: Worker failed"]


def test_app_cancels_poll_once_and_does_not_reschedule_after_destroy() -> None:
    scheduled: list[tuple[int, object]] = []
    cancelled: list[str] = []
    scan_closes: list[bool] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _after_id=None,
            _scan_after_id=None,
            event_bus=EventBus(),
            view_model=SimpleNamespace(status="Đã kết nối", endpoint="—", resolution="—"),
            status_label=SimpleNamespace(configure=lambda **_kwargs: None),
            endpoint_label=SimpleNamespace(configure=lambda **_kwargs: None),
            resolution_label=SimpleNamespace(configure=lambda **_kwargs: None),
            event_label=SimpleNamespace(configure=lambda **_kwargs: None),
            after=lambda delay, callback: scheduled.append((delay, callback)) or "poll-1",
            after_cancel=lambda callback_id: cancelled.append(callback_id),
            _device_scan=SimpleNamespace(close=lambda: scan_closes.append(True)),
            _poll_device_scan=lambda: None,
            _refresh_status=AutoCOCApp._refresh_status,
            _schedule_refresh=lambda: AutoCOCApp._schedule_refresh(app),
            _cancel_refresh=lambda: AutoCOCApp._cancel_refresh(app),
            _cancel_device_scan_heartbeat=lambda: (
                AutoCOCApp._cancel_device_scan_heartbeat(app)
            ),
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert getattr(app, "_after_id", None) == "poll-1"
    assert AutoCOCApp._begin_destroy(app) is True
    assert AutoCOCApp._begin_destroy(app) is False
    AutoCOCApp._refresh_status(app)

    assert cancelled == ["poll-1"]
    assert scheduled == [(250, AutoCOCApp._refresh_status)]
    assert scan_closes == [True]


def test_app_applies_scan_result_and_preserves_selected_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: "127.0.0.1:16384",
                set=lambda value: selected_values.append(value),
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )
    result = DeviceScanResult(
        generation=1,
        candidates=(
            DeviceCandidate("127.0.0.1:7555", True, "process"),
            DeviceCandidate("127.0.0.1:16384", True, "process"),
        ),
    )

    AutoCOCApp._apply_device_scan_result(app, result)

    assert app._device_endpoints == ("127.0.0.1:7555", "127.0.0.1:16384")
    assert selected_values[-1] == "127.0.0.1:16384"
    assert menu.configurations[-1] == {
        "values": ["127.0.0.1:7555", "127.0.0.1:16384"],
        "state": "normal",
    }
    assert connect_button.configurations[-1] == {"state": "normal"}
    assert scan_button.configurations[-1] == {"state": "normal"}


def test_app_empty_scan_disables_dropdown_and_connect(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=False,
            _device_endpoints=(),
            _device_scan=SimpleNamespace(active=False),
            view_model=view_model,
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: "",
                set=lambda value: selected_values.append(value),
            ),
            _render_device_controls=lambda selected=None: AutoCOCApp._render_device_controls(
                app, selected
            ),
        ),
    )

    AutoCOCApp._apply_device_scan_result(app, DeviceScanResult(generation=1))

    assert selected_values[-1] == "Không tìm thấy MuMu online"
    assert menu.configurations[-1] == {
        "values": ["Không tìm thấy MuMu online"],
        "state": "disabled",
    }
    assert connect_button.configurations[-1] == {"state": "disabled"}
    assert scan_button.configurations[-1] == {"state": "normal"}


def test_app_preserves_current_endpoint_when_rerendering_controls() -> None:
    menu = RecordingWidget()
    connect_button = RecordingWidget()
    scan_button = RecordingWidget()
    endpoint = "127.0.0.1:16384"
    selected_values: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _device_endpoints=("127.0.0.1:7555", endpoint),
            _device_scan=SimpleNamespace(active=False),
            device_menu=menu,
            connect_button=connect_button,
            scan_button=scan_button,
            device_endpoint=SimpleNamespace(
                get=lambda: endpoint,
                set=lambda value: selected_values.append(value),
            ),
        ),
    )

    AutoCOCApp._render_device_controls(app)

    assert menu.configurations[-1] == {
        "values": ["127.0.0.1:7555", endpoint],
        "state": "normal",
    }
    assert selected_values == [endpoint]


def test_manual_scan_error_clears_stale_devices_and_reports_one_modal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    coordinator = QueuedScanCoordinator(
        [DeviceScanResult(generation=1, error=RuntimeError("ADB unavailable"))]
    )
    app, selected_values = scan_app(view_model, coordinator)
    shown_errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "autococ.ui.app.messagebox.showerror",
        lambda title, message: shown_errors.append((title, message)),
    )

    AutoCOCApp._start_device_scan(app)
    AutoCOCApp._start_device_scan(app, interactive=False)
    AutoCOCApp._poll_device_scan(app)

    assert app._device_endpoints == ()
    assert selected_values[-1] == "Không tìm thấy MuMu online"
    assert app.connect_button.configurations[-1] == {"state": "disabled"}
    assert shown_errors == [("Quét MuMu thất bại", "ADB unavailable")]


def test_repeated_automatic_scan_errors_are_non_modal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    coordinator = QueuedScanCoordinator(
        [
            DeviceScanResult(generation=1, error=RuntimeError("ADB unavailable")),
            DeviceScanResult(generation=2, error=RuntimeError("ADB still unavailable")),
        ]
    )
    app, _selected_values = scan_app(view_model, coordinator)
    shown_errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "autococ.ui.app.messagebox.showerror",
        lambda title, message: shown_errors.append((title, message)),
    )

    AutoCOCApp._start_device_scan(app, interactive=False)
    AutoCOCApp._start_device_scan(app)
    AutoCOCApp._poll_device_scan(app)
    AutoCOCApp._start_device_scan(app, interactive=False)
    AutoCOCApp._start_device_scan(app)
    AutoCOCApp._poll_device_scan(app)

    assert shown_errors == []
    assert view_model.status == "Quét MuMu thất bại: ADB still unavailable"
    assert app.scan_button.configurations[-1] == {"state": "normal"}


def test_app_connects_exact_dropdown_endpoint(tmp_path: Path) -> None:
    view_model = DashboardViewModel(ConfigStore(tmp_path / "app.json"), FakeAdapter())
    candidates = view_model.refresh_online_devices()
    view_model.apply_online_devices(candidates, current_endpoint=None)
    connected: list[str] = []
    view_model.connect_selected = lambda candidate: connected.append(candidate.endpoint)  # type: ignore[method-assign]
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=view_model,
            device_endpoint=SimpleNamespace(get=lambda: "127.0.0.1:16384"),
        ),
    )

    AutoCOCApp._connect(app)

    assert connected == ["127.0.0.1:16384"]
