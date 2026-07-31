from pydantic import BaseModel, ConfigDict, Field, field_validator

from autococ.deployment.models import Direction
from autococ.domain import BotMode, WallResourceMode


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class WallUpgradePolicy(StrictModel):
    enabled: bool = False
    after_attacks_enabled: bool = True
    after_attacks_count: int = Field(default=10, ge=1, le=10_000)
    when_resource_full_enabled: bool = True
    resource_mode: WallResourceMode = WallResourceMode.BOTH

    def should_trigger(self, *, attacks: int, resource_full: bool) -> bool:
        if not self.enabled:
            return False
        attack_trigger = self.after_attacks_enabled and attacks >= self.after_attacks_count
        full_trigger = self.when_resource_full_enabled and resource_full
        return attack_trigger or full_trigger


class MainVillageSettings(StrictModel):
    min_gold: int = Field(default=500_000, ge=0)
    min_elixir: int = Field(default=500_000, ge=0)
    min_dark_elixir: int = Field(default=100, ge=0)
    min_gold_elixir_sum: int = Field(default=1_000_000, ge=0)
    max_battles_per_run: int = Field(default=0, ge=0)
    combo_name: str = "electro_dragon"
    custom_combo_path: str | None = None
    deployment_direction: Direction = Direction.TOP_LEFT
    wall: WallUpgradePolicy = Field(default_factory=lambda: WallUpgradePolicy(enabled=True))

    @field_validator("max_battles_per_run")
    @classmethod
    def normalize_binary_run_limit(cls, value: int) -> int:
        return 1 if value > 0 else 0


class BuilderBaseSettings(StrictModel):
    two_stage_enabled: bool = True
    combo_name: str = "spread_all"
    ability_first_delay_s: float = Field(default=10.0, ge=1.0, le=60.0)
    ability_interval_s: float = Field(default=15.0, ge=5.0, le=60.0)
    ability_max_uses: int = Field(default=8, ge=1, le=12)
    max_battles_per_run: int = Field(default=1, ge=0)
    wall: WallUpgradePolicy = Field(default_factory=lambda: WallUpgradePolicy(enabled=True))


class ClanGamesSettings(StrictModel):
    enabled_groups: set[str] = Field(
        default_factory=lambda: {
            "loot",
            "heroes",
            "specific",
            "troops",
            "walls",
            "spells",
            "machines",
            "shared",
        }
    )
    excluded_tasks: set[str] = Field(default_factory=set)
    allowed_villages: set[BotMode] = Field(
        default_factory=lambda: {BotMode.MAIN_VILLAGE, BotMode.BUILDER_BASE}
    )


class AppConfig(StrictModel):
    schema_version: int = 1
    selected_mode: BotMode = BotMode.MAIN_VILLAGE
    manual_adb_endpoint: str | None = None
    allow_live_input: bool = False
    main_village: MainVillageSettings = Field(default_factory=MainVillageSettings)
    builder_base: BuilderBaseSettings = Field(default_factory=BuilderBaseSettings)
    clan_games: ClanGamesSettings = Field(default_factory=ClanGamesSettings)


__all__ = [
    "AppConfig",
    "BotMode",
    "BuilderBaseSettings",
    "ClanGamesSettings",
    "MainVillageSettings",
    "WallResourceMode",
    "WallUpgradePolicy",
]
