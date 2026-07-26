from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from autococ.config.models import AppConfig
from autococ.config.store import ConfigStore
from autococ.domain import BotMode, WallResourceMode
from autococ.emulators.mumu import DeviceCandidate
from autococ.events import BotEvent, BotState, EventBus
from autococ.ui.app import AutoCOCApp
from autococ.ui.view_model import DashboardViewModel


class FakeSession:
    serial = "127.0.0.1:7555"

    def screen_size(self) -> object:
        return SimpleNamespace(width=1600, height=900)

    def capture_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfixture"


class FakeAdapter:
    def discover(self, manual_endpoint: str | None = None) -> list[DeviceCandidate]:
        return [DeviceCandidate("127.0.0.1:7555", True, "adb")]

    def connect(self, candidate: DeviceCandidate) -> FakeSession:
        return FakeSession()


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


def test_app_polls_events_without_creating_a_tk_window() -> None:
    events = EventBus()
    events.publish(BotEvent(state=BotState.RUNNING, message="Đang tấn công"))
    configured: list[str] = []
    scheduled: list[tuple[int, object]] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            event_bus=events,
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
            _refresh_status=AutoCOCApp._refresh_status,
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


def test_app_polls_a_bounded_event_batch() -> None:
    events = EventBus()
    for number in range(26):
        events.publish(BotEvent(state=BotState.RUNNING, message=f"Sự kiện {number}"))
    configured: list[str] = []
    app = cast(
        AutoCOCApp,
        SimpleNamespace(
            event_bus=events,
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
            _refresh_status=AutoCOCApp._refresh_status,
        ),
    )

    AutoCOCApp._refresh_status(app)

    assert configured[-1] == "Bot: Sự kiện 24"
    assert [event.message for event in events.drain()] == ["Sự kiện 25"]
