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
    assert detection.bounds.left == 20
    assert detection.bounds.top == 10
    assert detection.bounds.right == 23
    assert detection.bounds.bottom == 13


def test_matcher_rejects_different_channel_counts() -> None:
    scene = np.zeros((40, 40, 3), dtype=np.uint8)
    template = np.zeros((5, 5, 4), dtype=np.uint8)
    template[0, 0, 0] = 255

    with pytest.raises(ValueError, match="same dimensions"):
        TemplateMatcher().find_best(scene, template, threshold=0.95)


@pytest.mark.parametrize(
    ("threshold", "message"),
    [
        (-0.01, "between 0.0 and 1.0"),
        (1.01, "between 0.0 and 1.0"),
        (float("nan"), "finite"),
    ],
)
def test_matcher_rejects_invalid_thresholds(
    threshold: float, message: str
) -> None:
    scene = np.zeros((10, 10), dtype=np.uint8)
    template = np.array([[0, 255], [255, 0]], dtype=np.uint8)

    with pytest.raises(ValueError, match=message):
        TemplateMatcher().find_best(scene, template, threshold=threshold)


@pytest.mark.parametrize(
    ("scene", "template", "message"),
    [
        (
            np.empty((0, 10), dtype=np.uint8),
            np.array([[0, 255], [255, 0]], dtype=np.uint8),
            "scene must be a non-empty",
        ),
        (
            np.zeros((10, 10), dtype=np.uint8),
            np.empty((0, 2), dtype=np.uint8),
            "template must be a non-empty",
        ),
        (
            np.zeros((10,), dtype=np.uint8),
            np.zeros((2,), dtype=np.uint8),
            "scene must be a non-empty",
        ),
        (
            np.zeros((10, 10, 1, 1), dtype=np.uint8),
            np.zeros((2, 2, 1, 1), dtype=np.uint8),
            "scene must be a non-empty",
        ),
    ],
)
def test_matcher_rejects_empty_or_unsupported_images(
    scene: np.ndarray, template: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TemplateMatcher().find_best(scene, template, threshold=0.9)


def test_matcher_rejects_template_larger_than_scene() -> None:
    scene = np.zeros((5, 6), dtype=np.uint8)
    template = np.zeros((6, 6), dtype=np.uint8)
    template[0, 0] = 255

    with pytest.raises(ValueError, match="template height and width"):
        TemplateMatcher().find_best(scene, template, threshold=0.9)


def test_matcher_rejects_constant_template_even_at_zero_threshold() -> None:
    scene = np.zeros((10, 10), dtype=np.uint8)
    template = np.full((2, 2), 255, dtype=np.uint8)

    assert TemplateMatcher().find_best(scene, template, threshold=0.0) is None
