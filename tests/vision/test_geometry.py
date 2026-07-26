from autococ.vision.geometry import Point, Rect, ScreenGeometry


def test_coordinates_scale_from_reference_resolution() -> None:
    geometry = ScreenGeometry(reference_width=1600, reference_height=900)

    assert geometry.to_device(Point(800, 450), width=1280, height=720) == Point(640, 360)
    assert geometry.rect_to_device(
        Rect(100, 200, 300, 400),
        width=1280,
        height=720,
    ) == Rect(80, 160, 240, 320)
