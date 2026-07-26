import json
from pathlib import Path

from autococ.config.models import AppConfig, BotMode, WallResourceMode
from autococ.config.store import ConfigStore


def test_defaults_match_approved_design() -> None:
    config = AppConfig()

    assert config.selected_mode is BotMode.MAIN_VILLAGE
    assert config.main_village.min_gold == 500_000
    assert config.main_village.min_elixir == 500_000
    assert config.main_village.min_dark_elixir == 100
    assert config.main_village.min_gold_elixir_sum == 1_000_000
    assert config.main_village.wall.resource_mode is WallResourceMode.BOTH
    assert config.main_village.wall.should_trigger(attacks=10, resource_full=False)
    assert config.main_village.wall.should_trigger(attacks=0, resource_full=True)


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
