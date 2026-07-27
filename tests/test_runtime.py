from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import autococ.__main__ as entry_point
from autococ.config.models import AppConfig
from autococ.controller import BotController, CancellationToken
from autococ.domain import BotMode
from autococ.events import BotState, EventBus
from autococ.main_village import SafetyStop
from autococ.runtime import AutomationRuntime, UnsupportedModeError
from autococ.vision.geometry import Rect


@dataclass
class RecordingEngine:
    received_token: CancellationToken | None = None

    def run(self, token: CancellationToken) -> None:
        self.received_token = token


class Token:
    def checkpoint(self) -> None:
        return


def test_runtime_creates_one_main_village_engine_from_a_deep_snapshot() -> None:
    config = AppConfig()
    session = object()
    created: list[tuple[object, object]] = []
    engine = RecordingEngine()

    def factory(received_session: object, settings: object, _events: EventBus) -> RecordingEngine:
        created.append((received_session, settings))
        return engine

    runtime = AutomationRuntime(
        cast(object, session), config, EventBus(), main_village_factory=factory
    )
    config.main_village.min_gold = 1

    runtime.worker(BotMode.MAIN_VILLAGE, cast(CancellationToken, Token()))

    assert created[0][0] is session
    assert created[0][1].min_gold == 500_000
    assert len(created) == 1
    assert engine.received_token is not None


@pytest.mark.parametrize("mode", [BotMode.BUILDER_BASE, BotMode.CLAN_GAMES])
def test_runtime_rejects_unimplemented_modes(mode: BotMode) -> None:
    runtime = AutomationRuntime(cast(object, object()), AppConfig(), EventBus())

    with pytest.raises(UnsupportedModeError, match="Chưa triển khai"):
        runtime.worker(mode, cast(CancellationToken, Token()))


def test_runtime_preserves_safety_stop_for_controller_error_handling() -> None:
    def factory(_session: object, _settings: object, _events: EventBus) -> object:
        return SimpleNamespace(run=lambda _token: (_ for _ in ()).throw(SafetyStop("unsafe")))

    events = EventBus()
    runtime = AutomationRuntime(
        cast(object, object()),
        AppConfig(),
        events,
        main_village_factory=factory,
    )
    controller = BotController(events)

    controller.start(BotMode.MAIN_VILLAGE, runtime.worker)
    controller.join(1.0)

    assert any(
        event.state is BotState.ERROR and event.message == "unsafe"
        for event in events.drain()
    )


def test_main_village_factory_uses_project_assets_and_the_exact_connected_session(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = cast(Path, tmp_path)
    session = cast(object, object())
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        entry_point,
        "MainVillageAssetRegistry",
        lambda root: calls.update(templates=root) or object(),
    )
    monkeypatch.setattr(
        entry_point,
        "ResourceDigitReader",
        lambda root: calls.update(digits=root) or object(),
    )
    monkeypatch.setattr(entry_point, "MainVillageVision", lambda _assets, **_kwargs: object())
    monkeypatch.setattr(entry_point, "DeploymentCatalog", lambda *_args: object())
    monkeypatch.setattr(
        entry_point,
        "DeploymentExecutor",
        lambda received_session, _assets, **kwargs: calls.update(
            executor_session=received_session,
            gem_exclusions=kwargs.get("gem_exclusions"),
        )
        or object(),
    )
    monkeypatch.setattr(
        entry_point,
        "MainVillageDevicePort",
        lambda received_session, *_args: calls.update(
            port_session=received_session,
            direction=_args[-1],
        )
        or object(),
    )
    monkeypatch.setattr(entry_point, "MainVillageEngine", lambda *_args, **_kwargs: object())

    factory = entry_point.build_main_village_factory(base_dir)

    settings = AppConfig().main_village
    settings.deployment_direction = "bottom_right"
    factory(cast(object, session), settings, EventBus())

    assert calls["templates"] == base_dir / "assets" / "templates"
    assert calls["digits"] == base_dir / "assets" / "templates" / "scid_chars"
    assert calls["executor_session"] is session
    assert calls["gem_exclusions"] == (Rect(1500, 0, 1600, 100),)
    assert calls["port_session"] is session
    assert calls["direction"] == "bottom_right"


@pytest.mark.parametrize(
    ("run_limit", "expected_continuous", "expected_max_battles"),
    [(1, False, 1), (0, True, None)],
)
def test_main_village_factory_maps_persisted_run_limit_to_engine_mode(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
    run_limit: int,
    expected_continuous: bool,
    expected_max_battles: int | None,
) -> None:
    base_dir = cast(Path, tmp_path)
    calls: dict[str, object] = {}
    monkeypatch.setattr(entry_point, "MainVillageAssetRegistry", lambda _root: object())
    monkeypatch.setattr(entry_point, "ResourceDigitReader", lambda _root: object())
    monkeypatch.setattr(entry_point, "MainVillageVision", lambda _assets, **_kwargs: object())
    monkeypatch.setattr(entry_point, "DeploymentCatalog", lambda *_args: object())
    monkeypatch.setattr(entry_point, "DeploymentExecutor", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(entry_point, "MainVillageDevicePort", lambda *_args: object())
    monkeypatch.setattr(
        entry_point,
        "MainVillageEngine",
        lambda *_args, **kwargs: calls.update(kwargs) or object(),
    )

    settings = AppConfig().main_village
    settings.max_battles_per_run = run_limit
    entry_point.build_main_village_factory(base_dir)(cast(object, object()), settings, EventBus())

    assert calls == {
        "continuous": expected_continuous,
        "max_battles": expected_max_battles,
    }
