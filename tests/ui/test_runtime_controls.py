from collections import deque
from types import SimpleNamespace
from typing import cast

import pytest

from autococ.domain import BotMode
from autococ.events import BotEvent, BotState, EventBus
from autococ.ui.app import AutoCOCApp


class RecordingButton:
    def __init__(self) -> None:
        self.values: list[dict[str, object]] = []

    def configure(self, **values: object) -> None:
        self.values.append(values)


class RecordingActivityBox(RecordingButton):
    def delete(self, _start: str, _end: str) -> None:
        pass

    def insert(self, _position: str, _text: str) -> None:
        pass

    def see(self, _position: str) -> None:
        pass


class RecordingVariable:
    def __init__(self, value: object) -> None:
        self.value = value

    def get(self) -> object:
        return self.value

    def set(self, value: object) -> None:
        self.value = value


class BuildWidget:
    created: list["BuildWidget"] = []

    def __init__(self, *_args: object, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.bindings: list[str] = []
        BuildWidget.created.append(self)

    def bind(self, event: str, _callback: object) -> None:
        self.bindings.append(event)

    def pack(self, **_kwargs: object) -> None:
        pass


class BuildEntry(BuildWidget):
    pass


def fake_ctk() -> SimpleNamespace:
    return SimpleNamespace(
        BooleanVar=RecordingVariable,
        CTkCheckBox=BuildWidget,
        CTkEntry=BuildEntry,
        CTkFrame=BuildWidget,
        CTkLabel=BuildWidget,
        CTkOptionMenu=BuildWidget,
        StringVar=RecordingVariable,
    )


class RecordingController:
    def __init__(self, state: BotState = BotState.IDLE) -> None:
        self.state = state
        self.calls: list[object] = []

    def start(self, mode: BotMode, worker: object) -> None:
        self.calls.append(("start", mode, worker))
        self.state = BotState.RUNNING

    def pause(self) -> None:
        self.calls.append("pause")
        self.state = BotState.PAUSED

    def resume(self) -> None:
        self.calls.append("resume")
        self.state = BotState.RUNNING

    def stop(self) -> None:
        self.calls.append("stop")

    def join(self, timeout: float) -> None:
        self.calls.append(("join", timeout))


def app_for(
    *,
    mode: BotMode = BotMode.MAIN_VILLAGE,
    verified_session: object | None = None,
    allow_live_input: bool = False,
    state: BotState = BotState.IDLE,
) -> tuple[AutoCOCApp, RecordingController]:
    controller = RecordingController(state)
    view_model = SimpleNamespace(
        config=SimpleNamespace(selected_mode=mode, allow_live_input=allow_live_input),
        has_verified_session=verified_session is not None,
        connected_session=verified_session,
        snapshot_config=lambda: SimpleNamespace(),
    )
    runtime = SimpleNamespace(worker=object())
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            view_model=view_model,
            controller=controller,
            event_bus=EventBus(),
            activity_journal=SimpleNamespace(record=lambda _events: ()),
            _activity_lines=deque(maxlen=500),
            activity_textbox=RecordingActivityBox(),
            runtime_factory=lambda _session, _config, _events: runtime,
            start_button=RecordingButton(),
            pause_button=RecordingButton(),
            stop_button=RecordingButton(),
            _bot_state=state,
            _start_requested=False,
            _stop_requested=False,
            session_loot={"gold": 0, "elixir": 0, "dark_elixir": 0},
            session_loot_variables={},
            _closed=False,
            _device_scan=SimpleNamespace(close=lambda: None),
            _cancel_refresh=lambda: None,
            _heartbeat_cancels=[],
            _cancel_device_scan_heartbeat=lambda: app._heartbeat_cancels.append(True),
        ),
    )
    return app, controller


def test_start_is_gated_by_verified_connection_and_explicit_live_input() -> None:
    app, _controller = app_for()

    AutoCOCApp._sync_runtime_controls(app)

    assert app.start_button.values[-1] == {"state": "disabled"}

    app, _controller = app_for(verified_session=object())
    AutoCOCApp._sync_runtime_controls(app)
    assert app.start_button.values[-1] == {"state": "disabled"}

    app, _controller = app_for(verified_session=object(), allow_live_input=True)
    AutoCOCApp._sync_runtime_controls(app)
    assert app.start_button.values[-1] == {"state": "normal"}


def test_error_controls_keep_start_and_pause_disabled_but_enable_stop() -> None:
    app, _controller = app_for(
        verified_session=object(), allow_live_input=True, state=BotState.ERROR
    )

    AutoCOCApp._sync_runtime_controls(app)

    assert app.start_button.values[-1] == {"state": "disabled"}
    assert app.pause_button.values[-1] == {
        "text": "Tạm dừng",
        "state": "disabled",
    }
    assert app.stop_button.values[-1] == {"state": "normal"}


def test_format_event_message_bounds_only_long_messages() -> None:
    assert AutoCOCApp._format_event_message("short") == "short"
    assert AutoCOCApp._format_event_message("x" * 41) == ("x" * 39) + "…"


def test_start_uses_the_connected_session_snapshot_and_selected_runtime_worker() -> None:
    session = object()
    app, controller = app_for(verified_session=session, allow_live_input=True)

    AutoCOCApp._start(app)

    expected_worker = app.runtime_factory(
        session,
        app.view_model.snapshot_config(),
        app.event_bus,
    ).worker
    assert controller.calls == [("start", BotMode.MAIN_VILLAGE, expected_worker)]


def test_one_battle_checkbox_saves_unchecked_as_continuous() -> None:
    saved: list[bool] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            one_battle_only=SimpleNamespace(get=lambda: False),
            view_model=SimpleNamespace(set_one_battle_only=saved.append),
        ),
    )

    AutoCOCApp._save_one_battle_only(app)

    assert saved == [False]


def test_main_village_uses_one_battle_checkbox_and_normalizes_saved_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autococ.ui.app as app_module

    BuildWidget.created.clear()
    monkeypatch.setattr(app_module, "ctk", fake_ctk())
    saved: list[bool] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            resource_variables={},
            view_model=SimpleNamespace(
                config=SimpleNamespace(
                    main_village=SimpleNamespace(
                        min_gold=1,
                        min_elixir=2,
                        min_dark_elixir=3,
                        min_gold_elixir_sum=4,
                        max_battles_per_run=7,
                    )
                ),
                set_one_battle_only=saved.append,
            ),
            _save_main_settings=lambda: None,
            _save_one_battle_only=AutoCOCApp._save_one_battle_only,
            _save_deployment_direction=lambda _value: None,
        ),
    )

    AutoCOCApp._build_resource_settings(app, BuildWidget())

    labels = [widget.kwargs.get("text") for widget in BuildWidget.created]
    assert "Chỉ chạy 1 trận rồi dừng" in labels
    assert "Số trận mỗi lần chạy (0 = liên tục)" not in labels
    assert len([widget for widget in BuildWidget.created if isinstance(widget, BuildEntry)]) == 4
    assert app.one_battle_only.get() is True

    AutoCOCApp._save_one_battle_only(app)
    assert saved == [True]


def test_successful_main_village_start_resets_session_loot() -> None:
    app, _controller = app_for(verified_session=object(), allow_live_input=True)
    variables = {name: RecordingVariable("999") for name in ("gold", "elixir", "dark_elixir")}
    app.session_loot = {"gold": 999, "elixir": 999, "dark_elixir": 999}
    app.session_loot_variables = variables

    AutoCOCApp._start(app)

    assert {name: variable.get() for name, variable in variables.items()} == {
        "gold": "0",
        "elixir": "0",
        "dark_elixir": "0",
    }
    assert app.session_loot == {"gold": 0, "elixir": 0, "dark_elixir": 0}


def test_failed_main_village_start_preserves_session_loot() -> None:
    app, _controller = app_for(verified_session=object(), allow_live_input=True)
    app.session_loot = {"gold": 10, "elixir": 20, "dark_elixir": 3}
    app.session_loot_variables = {
        name: RecordingVariable(str(value)) for name, value in app.session_loot.items()
    }

    def fail_start(_mode: BotMode, _worker: object) -> None:
        raise RuntimeError("start failed")

    app.controller.start = fail_start

    with pytest.raises(RuntimeError, match="start failed"):
        AutoCOCApp._start(app)

    assert app.session_loot == {"gold": 10, "elixir": 20, "dark_elixir": 3}


def test_pause_control_resumes_when_controller_is_paused() -> None:
    app, controller = app_for(
        verified_session=object(),
        allow_live_input=True,
        state=BotState.PAUSED,
    )

    AutoCOCApp._toggle_pause(app)
    AutoCOCApp._sync_runtime_controls(app)

    assert controller.calls == ["resume"]
    assert app.pause_button.values[-1] == {"text": "Tiếp tục", "state": "normal"}


def test_builder_can_start_but_clan_games_remains_unimplemented() -> None:
    app, _controller = app_for(
        mode=BotMode.BUILDER_BASE, verified_session=object(), allow_live_input=True
    )
    AutoCOCApp._sync_runtime_controls(app)
    assert app.start_button.values[-1] == {"state": "normal"}

    app, _controller = app_for(
        mode=BotMode.CLAN_GAMES, verified_session=object(), allow_live_input=True
    )
    AutoCOCApp._sync_runtime_controls(app)
    assert app.start_button.values[-1] == {"state": "disabled"}
    assert AutoCOCApp._mode_message(BotMode.CLAN_GAMES) == "Chưa triển khai"


def test_start_passes_builder_mode_to_controller() -> None:
    session = object()
    app, controller = app_for(
        mode=BotMode.BUILDER_BASE, verified_session=session, allow_live_input=True
    )

    AutoCOCApp._start(app)

    assert controller.calls[0][:2] == ("start", BotMode.BUILDER_BASE)


def test_stop_is_non_blocking_and_close_waits_at_most_two_seconds() -> None:
    app, controller = app_for(verified_session=object(), allow_live_input=True)

    AutoCOCApp._stop(app)
    assert controller.calls == ["stop"]

    assert AutoCOCApp._begin_destroy(app) is True
    assert controller.calls == ["stop", "stop", ("join", 2.0)]
    assert app._heartbeat_cancels == [True]


def test_closed_device_scan_heartbeat_does_not_start_or_reschedule() -> None:
    starts: list[bool] = []
    schedules: list[bool] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            _closed=True,
            _scan_after_id="stale-heartbeat",
            _start_device_scan=lambda: starts.append(True),
            _schedule_device_scan_heartbeat=lambda: schedules.append(True),
        ),
    )

    AutoCOCApp._device_scan_heartbeat(app)

    assert app._scan_after_id is None
    assert starts == []
    assert schedules == []


def test_event_drain_drives_pause_resume_completion_and_error_controls() -> None:
    app, controller = app_for(verified_session=object(), allow_live_input=True)
    controller.state = BotState.IDLE
    app.view_model.status = "connected"
    app.view_model.endpoint = "127.0.0.1:7555"
    app.view_model.resolution = "1600 × 900"
    app.status_label = RecordingButton()
    app.endpoint_label = RecordingButton()
    app.resolution_label = RecordingButton()
    app.event_label = RecordingButton()
    app._poll_device_scan = lambda: None
    app._schedule_refresh = lambda: None
    app._bot_state = BotState.IDLE

    app.event_bus.publish(BotEvent(state=BotState.PAUSED, message="Paused"))
    AutoCOCApp._refresh_status(app)
    assert app.pause_button.values[-1] == {"text": "Tiếp tục", "state": "normal"}

    app.event_bus.publish(BotEvent(state=BotState.RUNNING, message="Resumed"))
    AutoCOCApp._refresh_status(app)
    assert app.pause_button.values[-1] == {"text": "Tạm dừng", "state": "normal"}

    app.event_bus.publish(BotEvent(state=BotState.IDLE, message="Stopped"))
    AutoCOCApp._refresh_status(app)
    assert app.pause_button.values[-1] == {"text": "Tạm dừng", "state": "disabled"}

    app.event_bus.publish(BotEvent(state=BotState.ERROR, message="unsafe"))
    app.event_bus.publish(BotEvent(state=BotState.IDLE, message="Stopped"))
    AutoCOCApp._refresh_status(app)
    assert app._bot_state is BotState.IDLE
    assert app.event_label.values[-1] == {"text": "Bot: Stopped"}
