import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autococ.config.models import AppConfig, BotMode, WallResourceMode
from autococ.config.store import ConfigStore


def test_defaults_match_approved_design() -> None:
    config = AppConfig()

    assert config.selected_mode is BotMode.MAIN_VILLAGE
    assert config.main_village.min_gold == 500_000
    assert config.main_village.min_elixir == 500_000
    assert config.main_village.min_dark_elixir == 100
    assert config.main_village.min_gold_elixir_sum == 1_000_000
    assert config.main_village.max_battles_per_run == 1
    assert config.main_village.deployment_direction == "top_left"
    assert config.main_village.wall.resource_mode is WallResourceMode.BOTH
    assert config.allow_live_input is False
    assert config.main_village.wall.should_trigger(attacks=10, resource_full=False)
    assert config.main_village.wall.should_trigger(attacks=0, resource_full=True)
    assert config.builder_base.two_stage_enabled is True
    assert config.builder_base.combo_name == "spread_all"
    assert config.builder_base.ability_first_delay_s == 10.0
    assert config.builder_base.ability_interval_s == 15.0
    assert config.builder_base.ability_max_uses == 8
    assert config.builder_base.max_battles_per_run == 1


def test_store_round_trips_atomically(tmp_path: Path) -> None:
    path = tmp_path / "app.json"
    store = ConfigStore(path)
    config = AppConfig()
    config.manual_adb_endpoint = "127.0.0.1:7555"

    store.save(config)

    assert store.load() == config
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_config_is_backed_up_and_replaced(tmp_path: Path) -> None:
    path = tmp_path / "app.json"
    path.write_text("{broken", encoding="utf-8")

    loaded = ConfigStore(path).load()

    assert loaded == AppConfig()
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1
    assert len(list(tmp_path.glob("app.invalid-*.json"))) == 1


def test_invalid_config_recoveries_in_same_second_preserve_each_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDatetime:
        @classmethod
        def now(cls, tz: object) -> datetime:
            assert tz is UTC
            return datetime(2026, 7, 26, 12, 0, 0, tzinfo=UTC)

    path = tmp_path / "app.json"
    store = ConfigStore(path)
    monkeypatch.setattr("autococ.config.store.datetime", FixedDatetime)

    path.write_text("{first", encoding="utf-8")
    store.load()
    path.write_text("{second", encoding="utf-8")
    store.load()

    backups = list(tmp_path.glob("app.invalid-*.json"))
    assert len(backups) == 2
    assert {backup.read_text(encoding="utf-8") for backup in backups} == {"{first", "{second"}
