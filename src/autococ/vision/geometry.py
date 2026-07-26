from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int


class ScreenGeometry:
    def __init__(self, reference_width: int, reference_height: int) -> None:
        self.reference_width = reference_width
        self.reference_height = reference_height

    def to_device(self, point: Point, *, width: int, height: int) -> Point:
        return Point(
            round(point.x * width / self.reference_width),
            round(point.y * height / self.reference_height),
        )

    def rect_to_device(self, rect: Rect, *, width: int, height: int) -> Rect:
        top_left = self.to_device(Point(rect.left, rect.top), width=width, height=height)
        bottom_right = self.to_device(
            Point(rect.right, rect.bottom),
            width=width,
            height=height,
        )
        return Rect(top_left.x, top_left.y, bottom_right.x, bottom_right.y)
