import hashlib
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest

from autococ.main_village.assets import MainVillageAssetRegistry
from autococ.main_village.models import (
    MainScene,
    OpponentResources,
    ResultResources,
    SceneObservation,
    Viewport,
)
from autococ.main_village.vision import (
    DARK_RECT,
    ELIXIR_RECT,
    GOLD_RECT,
    MainVillageVision,
    ResourceDigitReader,
    ResultResourceReader,
)
from autococ.vision.geometry import Point, Rect
from autococ.vision.templates import Detection

PROJECT_ROOT = Path(__file__).parents[2]
TEMPLATE_ROOT = PROJECT_ROOT / "assets" / "templates"
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures" / "main_village"
FIXTURE_HASHES = {
    "army_review_1600x900.png": "5d2728447cc75cef42fb6727d6fe1a3fe56200cd3b368ab623920613ac377856",
    "home_1600x900.png": "6909542793ef36132887c6b18d4b9fdddaaeaeaa06fcd137dabf98d76a4d50a9",
    "opponent_1600x900.png": "a063662a9fa2cf59b1ffc8484d3c52cd58eca885c4a154cbc56f5a8619e43d19",
}


class _RecordingDigitReader:
    def __init__(self) -> None:
        self.rois: list[Rect] = []
        self.thresholds: list[int | None] = []

    def read_roi(
        self,
        frame: np.ndarray,
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]]:
        self.rois.append(rect)
        self.thresholds.append(binary_threshold)
        return 1, [1.0]


class _ScriptedDigitReader:
    def __init__(self, scores: list[float]) -> None:
        self._scores = iter(scores)

    def read_roi(
        self,
        frame: np.ndarray,
        rect: Rect,
        *,
        binary_threshold: int | None = None,
    ) -> tuple[int, list[float]]:
        del frame, rect, binary_threshold
        return 1, [next(self._scores)]


class _ScriptedAnchorResultReader(ResultResourceReader):
    def __init__(self, digit_reader: _RecordingDigitReader, anchor: Detection) -> None:
        super().__init__(
            MainVillageAssetRegistry(TEMPLATE_ROOT),
            cast(ResourceDigitReader, digit_reader),
        )
        self._scripted_anchor = anchor

    def _find_anchors(
        self,
        panel: np.ndarray,
        icon: np.ndarray,
    ) -> list[Detection]:
        return [self._scripted_anchor]


def _png(frame: np.ndarray) -> bytes:
    encoded, payload = cv2.imencode(".png", frame)
    assert encoded
    return payload.tobytes()


def _paste_rgba(frame: np.ndarray, image: np.ndarray, *, left: int, top: int) -> None:
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0
    background = frame[top : top + image.shape[0], left : left + image.shape[1]]
    background[:] = (image[:, :, :3] * alpha + background * (1.0 - alpha)).astype(
        np.uint8
    )


def _synthetic_result_frame(
    gold: int = 123_456,
    elixir: int = 234_567,
    dark_elixir: int = 3_456,
    *,
    omit: str | None = None,
    duplicate: str | None = None,
    low_confidence_anchor: str | None = None,
    background: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    frame = np.full((900, 1600, 3), background, dtype=np.uint8)
    icon_files = {
        "gold": "icon_gold.png",
        "elixir": "icon_elixir.png",
        "dark_elixir": "icon_de.png",
    }
    values = {"gold": gold, "elixir": elixir, "dark_elixir": dark_elixir}
    rows = {"gold": 270, "elixir": 390, "dark_elixir": 510}
    icon_left = 500
    icon_width = 48
    gap = 8

    for role, value in values.items():
        if role == omit:
            continue
        icon = cv2.imread(
            str(TEMPLATE_ROOT / icon_files[role]),
            cv2.IMREAD_UNCHANGED,
        )
        assert icon is not None and icon.shape[2] == 4
        icon_height = round(icon.shape[0] * icon_width / icon.shape[1])
        scaled_icon = cv2.resize(icon, (icon_width, icon_height), interpolation=cv2.INTER_AREA)
        if role == low_confidence_anchor:
            scaled_icon[:, round(icon_width * 0.75) :] = 0
        top = rows[role]
        _paste_rgba(frame, scaled_icon, left=icon_left, top=top)
        if role == duplicate:
            _paste_rgba(frame, scaled_icon, left=icon_left + 260, top=top)

        digit_left = icon_left + icon_width + gap
        center_y = top + icon_height // 2
        for digit in str(value):
            glyph = cv2.imread(
                str(TEMPLATE_ROOT / "digits" / f"{digit}.png"),
                cv2.IMREAD_UNCHANGED,
            )
            assert glyph is not None
            glyph_top = center_y - glyph.shape[0] // 2
            _paste_rgba(frame, glyph, left=digit_left, top=glyph_top)
            digit_left += glyph.shape[1] + 3
    return frame


def _readable_low_confidence_glyph_frame() -> np.ndarray:
    image = cv2.imread(
        str(TEMPLATE_ROOT / "digits" / "4.png"),
        cv2.IMREAD_UNCHANGED,
    )
    assert image is not None
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    mask = np.where((gray > 100) & (image[:, :, 3] > 0), 255, 0).astype(
        np.uint8
    )
    points = cv2.findNonZero(mask)
    assert points is not None
    x, y, width, height = cv2.boundingRect(points)
    glyph = np.repeat(mask[y : y + height, x : x + width, None], 3, axis=2)
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    for rect in (GOLD_RECT, ELIXIR_RECT, DARK_RECT):
        top = rect.top + 10
        left = rect.left + 48
        frame[top : top + height, left : left + width] = glyph
    return frame


@pytest.fixture
def vision() -> MainVillageVision:
    registry = MainVillageAssetRegistry(TEMPLATE_ROOT)
    reader = ResourceDigitReader(TEMPLATE_ROOT / "digits")
    return MainVillageVision(registry, resource_reader=reader)


def test_approved_fixture_hashes_are_explicit() -> None:
    actual = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FIXTURE_ROOT.glob("*.png")
    }

    assert actual == FIXTURE_HASHES


def test_observation_models_are_immutable() -> None:
    scene = SceneObservation(MainScene.UNKNOWN, confidence=0.0)
    resources = OpponentResources.unreadable()
    viewport = Viewport(width=1600, height=900)

    with pytest.raises(FrozenInstanceError):
        scene.confidence = 1.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        resources.gold = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        viewport.width = 1  # type: ignore[misc]


def test_observes_home_fixture(vision: MainVillageVision) -> None:
    observation = vision.observe((FIXTURE_ROOT / "home_1600x900.png").read_bytes())

    assert observation.scene is MainScene.HOME
    assert observation.action_centers["home_attack"].y >= round(900 * 0.65)


def test_observes_current_my_army_review_fixture(vision: MainVillageVision) -> None:
    observation = vision.observe(
        (FIXTURE_ROOT / "army_review_1600x900.png").read_bytes()
    )

    assert observation.scene is MainScene.ARMY_REVIEW
    assert observation.scene_confidence >= 0.85
    assert observation.action_centers["army_attack"].x >= round(1600 * 0.65)
    assert observation.action_centers["army_attack"].y >= round(900 * 0.65)
    assert observation.resources == OpponentResources.unreadable()


@pytest.mark.parametrize(
    ("top", "bottom", "left", "right"),
    [
        (68, 115, 245, 405),
        (766, 838, 1258, 1569),
    ],
)
def test_my_army_review_requires_each_anchor(
    vision: MainVillageVision,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> None:
    frame = cv2.imread(
        str(FIXTURE_ROOT / "army_review_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None
    frame[top:bottom, left:right] = 0

    observation = vision.observe(_png(frame))

    assert observation.scene is MainScene.UNKNOWN
    assert observation.action_centers == {}


@pytest.mark.parametrize("template_name", ["find_match.png", "find_match_n.png"])
def test_observes_match_menu_from_either_find_button(
    vision: MainVillageVision,
    template_name: str,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    template = cv2.imread(str(TEMPLATE_ROOT / template_name), cv2.IMREAD_COLOR)
    assert template is not None
    frame[300 : 300 + template.shape[0], 600 : 600 + template.shape[1]] = template

    observation = vision.observe(_png(frame))

    assert observation.scene is MainScene.MATCH_MENU
    if template_name == "find_match.png":
        assert observation.find_match_available
        assert observation.action_centers["match_find"].x >= 600
    else:
        assert not observation.find_match_available
        assert observation.find_match_disabled
        assert observation.action_centers == {}


def test_observes_opponent_fixture_and_reads_loot(
    vision: MainVillageVision,
) -> None:
    observation = vision.observe(
        (FIXTURE_ROOT / "opponent_1600x900.png").read_bytes()
    )

    assert observation.scene is MainScene.OPPONENT
    assert observation.resources.gold == 482_537
    assert observation.resources.elixir == 491_794
    assert observation.resources.dark_elixir == 3_204
    assert observation.resources.confidence >= 0.85
    assert observation.action_centers["opponent_next"].x >= round(1600 * 0.65)


def test_reads_all_result_resources_from_synthetic_icon_anchors() -> None:
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    )

    result = reader.read(_synthetic_result_frame())

    assert result.gold == 123_456
    assert result.elixir == 234_567
    assert result.dark_elixir == 3_456
    assert result.confidence >= 0.85
    assert result.is_readable


def test_reads_result_resources_from_transparent_assets_on_colored_panel() -> None:
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    )

    result = reader.read(_synthetic_result_frame(background=(40, 70, 110)))

    assert result.gold == 123_456
    assert result.elixir == 234_567
    assert result.dark_elixir == 3_456
    assert result.is_readable


def test_result_reader_rejects_one_weak_resource_row() -> None:
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        cast(ResourceDigitReader, _ScriptedDigitReader([1.0, 1.0, 0.60])),
    )

    result = reader.read(_synthetic_result_frame(background=(40, 70, 110)))

    assert not result.is_readable
    assert result.confidence == pytest.approx(0.60)


@pytest.mark.parametrize(
    "frame",
    [
        _synthetic_result_frame(omit="dark_elixir"),
        _synthetic_result_frame(duplicate="gold"),
        _synthetic_result_frame(low_confidence_anchor="gold"),
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((900, 1600, 4), dtype=np.uint8),
    ],
    ids=[
        "missing-anchor",
        "duplicate-anchor",
        "low-confidence-anchor",
        "empty-frame",
        "invalid-channels",
    ],
)
def test_result_reader_fails_closed_for_unreadable_panels(frame: np.ndarray) -> None:
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    )

    assert not reader.read(frame).is_readable


def test_result_reader_rejects_values_below_its_confidence_gate() -> None:
    frame = _synthetic_result_frame()
    candidates = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    ).read(frame)
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
        min_confidence=0.97,
    )

    assert candidates.is_readable
    assert 0.85 <= candidates.confidence < 0.97
    assert not reader.read(frame).is_readable


@pytest.mark.parametrize(
    "bounds",
    [
        Rect(-260, 100, -212, 150),
        Rect(960, 100, 1008, 150),
        Rect(100, -30, 148, 20),
        Rect(100, 520, 148, 570),
    ],
    ids=["left", "right", "top", "bottom"],
)
def test_result_reader_rejects_numeric_roi_outside_result_panel_before_ocr(
    bounds: Rect,
) -> None:
    digit_reader = _RecordingDigitReader()
    anchor = Detection(score=1.0, center=Point(0, 0), bounds=bounds)
    reader = _ScriptedAnchorResultReader(digit_reader, anchor)

    result = reader.read(np.zeros((900, 1600, 3), dtype=np.uint8))

    assert not result.is_readable
    assert digit_reader.rois == []


def test_result_reader_never_reuses_opponent_available_loot() -> None:
    frame = cv2.imread(
        str(FIXTURE_ROOT / "opponent_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None
    reader = ResultResourceReader(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    )

    result = reader.read(frame)

    assert result == ResultResources.unreadable(confidence=result.confidence)


def test_vision_decodes_result_png_once_and_delegates_to_result_reader() -> None:
    vision = MainVillageVision(
        MainVillageAssetRegistry(TEMPLATE_ROOT),
        resource_reader=ResourceDigitReader(TEMPLATE_ROOT / "digits"),
    )

    result = vision.read_result_resources(_png(_synthetic_result_frame()))

    assert result.gold == 123_456
    assert result.elixir == 234_567
    assert result.dark_elixir == 3_456
    assert result.is_readable


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((900, 1600, 3), dtype=np.uint8),
        np.full((900, 1600, 3), 127, dtype=np.uint8),
        np.random.default_rng(7).integers(
            0,
            256,
            size=(900, 1600, 3),
            dtype=np.uint8,
        ),
    ],
)
def test_unstructured_frames_are_unknown(
    vision: MainVillageVision,
    frame: np.ndarray,
) -> None:
    assert vision.observe(_png(frame)).scene is MainScene.UNKNOWN


def test_missing_next_prevents_opponent_scene(vision: MainVillageVision) -> None:
    frame = cv2.imread(
        str(FIXTURE_ROOT / "opponent_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None
    frame[:, int(frame.shape[1] * 0.65) :] = 0

    assert vision.observe(_png(frame)).scene is MainScene.BATTLE


def test_observes_active_battle_from_surrender_button(
    vision: MainVillageVision,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    surrender = cv2.imread(str(TEMPLATE_ROOT / "surrender.png"), cv2.IMREAD_COLOR)
    assert surrender is not None
    frame[
        700 : 700 + surrender.shape[0],
        20 : 20 + surrender.shape[1],
    ] = surrender

    observation = vision.observe(_png(frame))

    assert observation.scene is MainScene.BATTLE
    assert observation.scene_confidence >= 0.85


def test_return_home_takes_precedence_over_star_templates(
    vision: MainVillageVision,
) -> None:
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    return_home = cv2.imread(str(TEMPLATE_ROOT / "return_home.png"), cv2.IMREAD_COLOR)
    star = cv2.imread(str(TEMPLATE_ROOT / "3star.png"), cv2.IMREAD_COLOR)
    assert return_home is not None
    assert star is not None
    frame[600 : 600 + return_home.shape[0], 700 : 700 + return_home.shape[1]] = (
        return_home
    )
    frame[300 : 300 + star.shape[0], 700 : 700 + star.shape[1]] = star

    observation = vision.observe(_png(frame))

    assert observation.scene is MainScene.RESULT
    assert observation.action_centers["result_return"].y >= round(900 * 0.5)


def test_readable_glyphs_below_confidence_threshold_return_no_numbers() -> None:
    frame = _readable_low_confidence_glyph_frame()
    candidates = ResourceDigitReader(
        TEMPLATE_ROOT / "digits",
        min_confidence=0.0,
    ).read(frame)
    resources = ResourceDigitReader(TEMPLATE_ROOT / "digits").read(frame)

    assert candidates.gold is not None
    assert candidates.elixir is not None
    assert candidates.dark_elixir is not None
    assert 0.0 < candidates.confidence < 0.85
    assert resources.confidence == pytest.approx(candidates.confidence)
    assert resources.confidence < 0.85
    assert resources.gold is None
    assert resources.elixir is None
    assert resources.dark_elixir is None


def test_digit_template_mapping_is_read_only() -> None:
    reader = ResourceDigitReader(TEMPLATE_ROOT / "digits")

    with pytest.raises(TypeError):
        reader._templates[10] = reader._templates[0]  # type: ignore[index]

    assert set(reader._templates) == set(range(10))


def test_cached_digit_templates_cannot_be_made_writeable_or_corrupted() -> None:
    reader = ResourceDigitReader(TEMPLATE_ROOT / "digits")
    cached = reader._templates[4]
    before = cached.copy()

    with pytest.raises(ValueError, match="WRITEABLE"):
        cached.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        cached[0, 0] = 255

    assert np.array_equal(cached, before)


def test_ambiguous_digit_template_returns_no_numbers(tmp_path: Path) -> None:
    digit_root = tmp_path / "digits"
    shutil.copytree(TEMPLATE_ROOT / "digits", digit_root)
    shutil.copy2(digit_root / "0.png", digit_root / "1.png")
    reader = ResourceDigitReader(digit_root)
    frame = cv2.imread(
        str(FIXTURE_ROOT / "opponent_1600x900.png"),
        cv2.IMREAD_COLOR,
    )
    assert frame is not None

    resources = reader.read(frame)

    assert resources.gold is None
    assert resources.elixir is None
    assert resources.dark_elixir is None


def test_viewport_comes_from_decoded_frame(vision: MainVillageVision) -> None:
    frame = np.zeros((450, 800, 3), dtype=np.uint8)

    observation = vision.observe(_png(frame))

    assert observation.viewport.width == 800
    assert observation.viewport.height == 450
