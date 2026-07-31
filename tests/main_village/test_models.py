from dataclasses import FrozenInstanceError

import pytest

from autococ.main_village.models import (
    RESULT_RESOURCE_MIN_CONFIDENCE,
    ResultResources,
)


def test_result_resources_are_immutable_and_readable_only_when_complete() -> None:
    resources = ResultResources(123_456, 234_567, 3_456, confidence=0.91)

    assert resources.is_readable
    with pytest.raises(FrozenInstanceError):
        resources.gold = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "resources",
    [
        ResultResources.unreadable(),
        ResultResources(None, 2, 3, confidence=0.9),
        ResultResources(1, None, 3, confidence=0.9),
        ResultResources(1, 2, None, confidence=0.9),
        ResultResources(-1, 2, 3, confidence=0.9),
        ResultResources(1, -2, 3, confidence=0.9),
        ResultResources(1, 2, -3, confidence=0.9),
    ],
)
def test_result_resources_reject_missing_or_negative_values(
    resources: ResultResources,
) -> None:
    assert not resources.is_readable


def test_result_resources_unreadable_preserves_diagnostic_confidence() -> None:
    assert ResultResources.unreadable(confidence=0.42) == ResultResources(
        None,
        None,
        None,
        confidence=0.42,
    )


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.849999, float("nan"), float("inf"), float("-inf")],
)
def test_complete_result_resources_require_finite_gate_confidence(
    confidence: float,
) -> None:
    resources = ResultResources(1, 2, 3, confidence=confidence)

    assert not resources.is_readable


def test_complete_result_resources_are_readable_at_exact_confidence_gate() -> None:
    resources = ResultResources(
        1,
        2,
        3,
        confidence=RESULT_RESOURCE_MIN_CONFIDENCE,
    )

    assert resources.is_readable
