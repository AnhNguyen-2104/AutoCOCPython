import numpy as np
import pytest

from autococ.vision.templates import TemplateMatcher


def test_matcher_returns_none_below_threshold() -> None:
    scene = np.zeros((40, 40), dtype=np.uint8)
    template = np.full((5, 5), 255, dtype=np.uint8)

    assert TemplateMatcher().find_best(scene, template, threshold=0.99) is None


def test_matcher_returns_center_and_score() -> None:
    scene = np.zeros((40, 40), dtype=np.uint8)
    template = np.array(
        [[0, 255, 0], [255, 255, 255], [0, 255, 0]],
        dtype=np.uint8,
    )
    scene[10:13, 20:23] = template

    detection = TemplateMatcher().find_best(scene, template, threshold=0.95)

    assert detection is not None
    assert detection.center.x == 21
    assert detection.center.y == 11
    assert detection.score >= 0.95


def test_matcher_rejects_different_channel_counts() -> None:
    scene = np.zeros((40, 40, 3), dtype=np.uint8)
    template = np.zeros((5, 5, 4), dtype=np.uint8)
    template[0, 0, 0] = 255

    with pytest.raises(ValueError, match="same dimensions"):
        TemplateMatcher().find_best(scene, template, threshold=0.95)
