"""Pure resource-acceptance policy for Main Village opponents."""

import math

from autococ.config.models import MainVillageSettings
from autococ.main_village.models import OpponentResources

MIN_RESOURCE_CONFIDENCE = 0.85


def meets_resource_thresholds(
    resources: OpponentResources,
    settings: MainVillageSettings,
) -> bool:
    """Accept only readable opponents meeting every configured threshold."""
    if (
        not math.isfinite(resources.confidence)
        or resources.confidence < MIN_RESOURCE_CONFIDENCE
        or resources.gold is None
        or resources.elixir is None
        or resources.dark_elixir is None
    ):
        return False
    return (
        resources.gold >= settings.min_gold
        and resources.elixir >= settings.min_elixir
        and resources.dark_elixir >= settings.min_dark_elixir
        and resources.gold + resources.elixir >= settings.min_gold_elixir_sum
    )
