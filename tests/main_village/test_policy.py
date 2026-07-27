import pytest

from autococ.config.models import MainVillageSettings
from autococ.main_village.models import OpponentResources
from autococ.main_village.policy import meets_resource_thresholds


def resources(
    *,
    gold: int = 500_000,
    elixir: int = 500_000,
    dark_elixir: int = 100,
) -> OpponentResources:
    return OpponentResources(
        gold=gold,
        elixir=elixir,
        dark_elixir=dark_elixir,
        confidence=1.0,
    )


def settings() -> MainVillageSettings:
    return MainVillageSettings(
        min_gold=500_000,
        min_elixir=500_000,
        min_dark_elixir=100,
        min_gold_elixir_sum=1_000_000,
    )


def test_accepts_exactly_all_resource_thresholds() -> None:
    assert meets_resource_thresholds(resources(), settings())


@pytest.mark.parametrize(
    ("candidate", "label"),
    [
        (resources(gold=499_999, elixir=500_001), "gold"),
        (resources(gold=500_001, elixir=499_999), "elixir"),
        (resources(dark_elixir=99), "dark elixir"),
        (resources(gold=499_999, elixir=500_000), "gold/elixir sum"),
    ],
)
def test_rejects_when_one_threshold_is_not_met(
    candidate: OpponentResources, label: str
) -> None:
    assert not meets_resource_thresholds(candidate, settings()), label


def test_rejects_unreadable_resources() -> None:
    assert not meets_resource_thresholds(OpponentResources.unreadable(), settings())


def test_rejects_readable_values_below_the_resource_confidence_gate() -> None:
    low_confidence = OpponentResources(
        gold=500_000,
        elixir=500_000,
        dark_elixir=100,
        confidence=0.84,
    )

    assert not meets_resource_thresholds(low_confidence, settings())
