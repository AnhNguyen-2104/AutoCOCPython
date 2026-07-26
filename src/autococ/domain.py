from enum import StrEnum


class BotMode(StrEnum):
    MAIN_VILLAGE = "main_village"
    BUILDER_BASE = "builder_base"
    CLAN_GAMES = "clan_games"


class WallResourceMode(StrEnum):
    GOLD = "gold"
    ELIXIR = "elixir"
    BOTH = "both"
