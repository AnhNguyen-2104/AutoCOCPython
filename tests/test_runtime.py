from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import autococ.__main__ as entry_point
from autococ.adb.session import DeviceSession
from autococ.config.models import AppConfig
from autococ.controller import BotController, CancellationToken
from autococ.domain import BotMode
from autococ.events import BotState, EventBus
from autococ.main_village import MainVillageEngine, SafetyStop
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


def test_runtime_creates_one_builder_engine_from_a_deep_snapshot() -> None:
    config = AppConfig()
    session = object()
    created: list[tuple[object, object]] = []
    engine = RecordingEngine()

    def factory(received_session: object, settings: object, _events: EventBus) -> RecordingEngine:
        created.append((received_session, settings))
        return engine

    runtime = AutomationRuntime(
        cast(object, session), config, EventBus(), builder_base_factory=factory
    )
    config.builder_base.ability_max_uses = 1

    runtime.worker(BotMode.BUILDER_BASE, cast(CancellationToken, Token()))

    assert created[0][0] is session
    assert created[0][1].ability_max_uses == 8
    assert len(created) == 1
    assert engine.received_token is not None


@pytest.mark.parametrize("mode", [BotMode.CLAN_GAMES])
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
    digit_reader = object()

    monkeypatch.setattr(
        entry_point,
        "MainVillageAssetRegistry",
        lambda root: calls.update(templates=root) or object(),
    )
    monkeypatch.setattr(
        entry_point,
        "ResourceDigitReader",
        lambda root: calls.update(digits=root) or digit_reader,
    )
    monkeypatch.setattr(entry_point, "ResultResourceReader", lambda *_args: object())
    monkeypatch.setattr(entry_point, "MainVillageVision", lambda _assets, **_kwargs: object())
    monkeypatch.setattr(entry_point, "DeploymentCatalog", lambda *_args: object())
    monkeypatch.setattr(
        entry_point,
        "DeploymentExecutor",
        lambda received_session, _assets, **kwargs: calls.update(
            executor_session=received_session,
            gem_exclusions=kwargs.get("gem_exclusions"),
            spell_count_reader=kwargs.get("spell_count_reader"),
        )
        or object(),
    )

    def make_port(received_session: object, *args: object) -> object:
        calls.update(
            port_session=received_session,
            direction=args[-2],
            port_events=args[-1],
        )
        return object()

    monkeypatch.setattr(
        entry_point,
        "MainVillageDevicePort",
        make_port,
    )
    monkeypatch.setattr(entry_point, "MainVillageEngine", lambda *_args, **_kwargs: object())

    factory = entry_point.build_main_village_factory(base_dir)

    settings = AppConfig().main_village
    settings.deployment_direction = "bottom_right"
    events = EventBus()
    factory(cast(object, session), settings, events)

    assert calls["templates"] == base_dir / "assets" / "templates"
    assert calls["digits"] == base_dir / "assets" / "templates" / "digits"
    assert calls["executor_session"] is session
    assert calls["gem_exclusions"] == (Rect(1500, 0, 1600, 100),)
    assert calls["spell_count_reader"] is digit_reader
    assert calls["port_session"] is session
    assert calls["direction"] == "bottom_right"
    assert calls["port_events"] is events


def test_main_village_factory_wires_the_result_resource_reader(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = cast(Path, tmp_path)
    calls: dict[str, object] = {}
    monkeypatch.setattr(entry_point, "MainVillageAssetRegistry", lambda _root: "assets")
    monkeypatch.setattr(entry_point, "ResourceDigitReader", lambda _root: "digits")
    monkeypatch.setattr(
        entry_point,
        "ResultResourceReader",
        lambda assets, digits: calls.update(result_reader=(assets, digits)) or "results",
    )
    monkeypatch.setattr(
        entry_point,
        "MainVillageVision",
        lambda _assets, **kwargs: calls.update(vision=kwargs) or "vision",
    )
    monkeypatch.setattr(entry_point, "DeploymentCatalog", lambda *_args: "catalog")
    monkeypatch.setattr(entry_point, "DeploymentExecutor", lambda *_args, **_kwargs: "executor")
    monkeypatch.setattr(entry_point, "MainVillageDevicePort", lambda *_args: "port")
    monkeypatch.setattr(entry_point, "MainVillageEngine", lambda *_args, **_kwargs: object())

    entry_point.build_main_village_factory(base_dir)(
        cast(DeviceSession, object()), AppConfig().main_village, EventBus()
    )

    assert calls["result_reader"] == ("assets", "digits")
    assert calls["vision"] == {
        "resource_reader": "digits",
        "result_resource_reader": "results",
    }


def test_repository_main_village_factory_accepts_its_digit_assets() -> None:
    project_root = Path(__file__).parents[1]
    session = cast(DeviceSession, object())

    engine = entry_point.build_main_village_factory(project_root)(
        session,
        AppConfig().main_village,
        EventBus(),
    )

    assert isinstance(engine, MainVillageEngine)


@pytest.mark.parametrize(
    ("run_limit", "expected_continuous", "expected_max_battles"),
    [(7, False, 1), (1, False, 1), (0, True, None)],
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
    constructed_settings: list[object] = []
    monkeypatch.setattr(entry_point, "MainVillageAssetRegistry", lambda _root: object())
    monkeypatch.setattr(entry_point, "ResourceDigitReader", lambda _root: object())
    monkeypatch.setattr(entry_point, "ResultResourceReader", lambda *_args: object())
    monkeypatch.setattr(entry_point, "MainVillageVision", lambda _assets, **_kwargs: object())
    monkeypatch.setattr(entry_point, "DeploymentCatalog", lambda *_args: object())
    monkeypatch.setattr(entry_point, "DeploymentExecutor", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        entry_point,
        "MainVillageDevicePort",
        lambda _session, _vision, _catalog, _executor, settings, *_args: (
            constructed_settings.append(settings) or object()
        ),
    )
    monkeypatch.setattr(
        entry_point,
        "MainVillageEngine",
        lambda _port, settings, _events, **kwargs: (
            constructed_settings.append(settings) or calls.update(kwargs) or object()
        ),
    )

    settings = AppConfig().main_village.model_copy(
        update={"max_battles_per_run": run_limit}
    )
    assert settings.max_battles_per_run == run_limit
    entry_point.build_main_village_factory(base_dir)(cast(object, object()), settings, EventBus())

    assert calls == {
        "continuous": expected_continuous,
        "max_battles": expected_max_battles,
    }
    assert [settings.max_battles_per_run for settings in constructed_settings] == [
        0 if expected_continuous else 1,
        0 if expected_continuous else 1,
    ]


@pytest.mark.parametrize("run_limit", [1, 3, 0])
def test_builder_factory_uses_packaged_assets_exact_session_and_persisted_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_limit: int
) -> None:
    class BuilderSession:
        frame_size_calls = 0

        def frame_size(self) -> object:
            self.frame_size_calls += 1
            return SimpleNamespace(width=1600, height=900)

    session = BuilderSession()
    calls: dict[str, object] = {}
    (tmp_path / "assets" / "templates").mkdir(parents=True)
    model_path = tmp_path / "assets" / "models" / "deploy_zone.onnx"
    model_path.parent.mkdir(parents=True)
    model_path.touch()
    monkeypatch.setattr(entry_point, "application_base_dir", lambda: tmp_path)
    monkeypatch.setattr(
        entry_point,
        "BuilderBaseAssetRegistry",
        lambda root: calls.update(templates=root) or "assets",
    )
    monkeypatch.setattr(entry_point, "TemplateMatcher", lambda: "matcher")
    monkeypatch.setattr(
        entry_point,
        "BuilderBaseVision",
        lambda assets, **kwargs: calls.update(vision=(assets, kwargs)) or "vision",
    )
    monkeypatch.setattr(
        entry_point,
        "BuilderDeployZoneDetector",
        lambda path, geometry: calls.update(model=(path, geometry)) or "zones",
    )
    monkeypatch.setattr(
        entry_point,
        "BuilderCardScanner",
        lambda assets, matcher, geometry: calls.update(
            cards=(assets, matcher, geometry)
        )
        or "cards",
    )
    monkeypatch.setattr(
        entry_point,
        "BuilderDeploymentExecutor",
        lambda received_session, **kwargs: calls.update(
            executor=(received_session, kwargs)
        )
        or "executor",
    )
    monkeypatch.setattr(
        entry_point,
        "BuilderBaseDevicePort",
        lambda received_session, vision, executor, settings: calls.update(
            port=(received_session, vision, executor, settings)
        )
        or "port",
    )
    monkeypatch.setattr(
        entry_point,
        "BuilderBaseEngine",
        lambda port, settings, events, **kwargs: calls.update(
            engine=(port, settings, events, kwargs)
        )
        or object(),
    )

    settings = AppConfig().builder_base
    settings.max_battles_per_run = run_limit
    entry_point.build_builder_base_factory()(session, settings, EventBus())

    assert calls["templates"] == tmp_path / "assets" / "templates"
    assert calls["model"][0] == tmp_path / "assets" / "models" / "deploy_zone.onnx"
    assert calls["executor"][0] is session
    assert callable(calls["executor"][1]["stage_validator"])
    assert calls["port"][0] is session
    assert calls["engine"][3] == {"max_battles": run_limit}
    assert session.frame_size_calls == 1


def test_builder_factory_rejects_non_reference_frame_size_before_composition() -> None:
    class WrongSizeSession:
        def frame_size(self) -> object:
            return SimpleNamespace(width=1280, height=720)

    with pytest.raises(RuntimeError, match="1600x900"):
        entry_point.build_builder_base_factory()(
            cast(object, WrongSizeSession()),
            AppConfig().builder_base,
            EventBus(),
        )
