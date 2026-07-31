import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autococ.config.models import (
    AppConfig,
    BotMode,
    BuilderBaseSettings,
    MainVillageSettings,
    WallResourceMode,
)
from autococ.config.store import ConfigStore


def test_defaults_match_approved_design() -> None:
    config = AppConfig()

    assert config.selected_mode is BotMode.MAIN_VILLAGE
    assert config.main_village.min_gold == 500_000
    assert config.main_village.min_elixir == 500_000
    assert config.main_village.min_dark_elixir == 100
    assert config.main_village.min_gold_elixir_sum == 1_000_000
    assert config.main_village.max_battles_per_run == 0
    assert MainVillageSettings().max_battles_per_run == 0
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


@pytest.mark.parametrize(
    ("persisted", "normalized"),
    [(0, 0), (1, 1), (7, 1)],
)
def test_main_village_run_limit_is_binary_without_changing_builder_base(
    persisted: int,
    normalized: int,
) -> None:
    assert MainVillageSettings(max_battles_per_run=persisted).max_battles_per_run == normalized
    assert BuilderBaseSettings(max_battles_per_run=7).max_battles_per_run == 7


def test_store_persists_legacy_positive_main_village_run_limit_as_one(
    tmp_path: Path,
) -> None:
    path = tmp_path / "app.json"
    payload = AppConfig().model_dump(mode="json")
    payload["main_village"]["max_battles_per_run"] = 7
    payload["builder_base"]["max_battles_per_run"] = 7
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = ConfigStore(path).load()
    persisted = json.loads(path.read_text(encoding="utf-8"))

    assert loaded.main_village.max_battles_per_run == 1
    assert persisted["main_village"]["max_battles_per_run"] == 1
    assert loaded.builder_base.max_battles_per_run == 7
    assert persisted["builder_base"]["max_battles_per_run"] == 7


def test_legacy_config_is_atomically_normalized_without_losing_existing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "app.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selected_mode": "builder_base",
                "manual_adb_endpoint": "127.0.0.1:16384",
                "allow_live_input": True,
                "main_village": {
                    "min_gold": 765432,
                    "combo_name": "dragon",
                },
                "builder_base": {
                    "combo_name": "legacy_spread",
                    "wall": {
                        "enabled": False,
                        "after_attacks_count": 7,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    replacements: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def record_replace(source: str | Path, destination: str | Path) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr("autococ.config.store.os.replace", record_replace)

    loaded = ConfigStore(path).load()

    assert loaded.selected_mode is BotMode.BUILDER_BASE
    assert loaded.manual_adb_endpoint == "127.0.0.1:16384"
    assert loaded.allow_live_input is True
    assert loaded.main_village.min_gold == 765432
    assert loaded.main_village.combo_name == "dragon"
    assert loaded.builder_base.combo_name == "legacy_spread"
    assert loaded.builder_base.wall.enabled is False
    assert loaded.builder_base.wall.after_attacks_count == 7
    assert loaded.builder_base.two_stage_enabled is True
    assert loaded.builder_base.ability_first_delay_s == 10.0
    assert loaded.builder_base.ability_interval_s == 15.0
    assert loaded.builder_base.ability_max_uses == 8
    assert loaded.builder_base.max_battles_per_run == 1
    assert len(replacements) == 1
    assert replacements[0][0].parent == tmp_path
    assert replacements[0][0].suffix == ".tmp"
    assert replacements[0][1] == path
    normalized = json.loads(path.read_text(encoding="utf-8"))
    assert normalized["main_village"]["min_gold"] == 765432
    assert normalized["builder_base"]["ability_first_delay_s"] == 10.0
    assert normalized["builder_base"]["ability_interval_s"] == 15.0
    assert normalized["builder_base"]["ability_max_uses"] == 8
    assert normalized["builder_base"]["max_battles_per_run"] == 1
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
