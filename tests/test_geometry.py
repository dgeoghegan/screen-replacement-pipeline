"""Specification for the quad geometry in screen_replacement.geometry that scoring needs."""
import pytest
from helpers import rectangle

from screen_replacement.geometry import truncated_sides, visible_iou

W, H = 600, 400
TV = rectangle(100, 100, 300, 200)  # 200 x 100


TRAPEZOID = [[100, 100], [300, 120], [300, 200], [100, 220]]


@pytest.mark.parametrize("a, b, expected", [
    pytest.param(TV, TV, 1.0, id="identical rectangle"),
    pytest.param(TRAPEZOID, TRAPEZOID, 1.0, id="identical trapezoid"),
    pytest.param(TV, rectangle(120, 100, 320, 200), 180 / 220, id="shifted 20px: (200-20)/(200+20)"),
    pytest.param(TV, rectangle(80, 90, 320, 210), 1 / 1.44, id="contained in a 1.2x box"),
    pytest.param(TV, rectangle(400, 300, 500, 380), 0.0, id="disjoint"),
])
def test_visible_iou_of_known_shapes(a, b, expected):
    assert visible_iou(a, b, W, H) == pytest.approx(expected)


def test_visible_iou_ignores_area_outside_the_image():
    cut_off = rectangle(-100, 100, 300, 200)
    clamped = rectangle(0, 100, 300, 200)
    assert visible_iou(cut_off, clamped, W, H) == pytest.approx(1.0)


def test_visible_iou_quad_entirely_outside_image():
    assert visible_iou(rectangle(-300, 100, -100, 200), TV, W, H) == 0.0


def test_truncated_sides_uses_a_two_pixel_tolerance():
    assert set(truncated_sides(rectangle(-1, 10, 100, 100), W, H)) == set()
    assert set(truncated_sides(rectangle(-3, -3, W + 3, H + 3), W, H)) == {"bottom", "left", "right", "top"}
