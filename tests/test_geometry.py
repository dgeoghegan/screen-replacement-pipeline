"""Specification for the quad geometry in screen_replacement.geometry that scoring needs."""
import pytest
from helpers import rectangle

from screen_replacement.geometry import truncated_sides, visible_iou

W, H = 600, 400
TV = rectangle(100, 100, 300, 200)  # 200 x 100


def test_visible_iou_identical():
    assert visible_iou(TV, TV, W, H) == pytest.approx(1.0)


def test_visible_iou_identical_non_rectangle():
    trapezoid = [[100, 100], [300, 120], [300, 200], [100, 220]]
    assert visible_iou(trapezoid, trapezoid, W, H) == pytest.approx(1.0)


def test_visible_iou_shifted():
    k = 20
    assert visible_iou(TV, rectangle(100 + k, 100, 300 + k, 200), W, H) == pytest.approx((200 - k) / (200 + k))


def test_visible_iou_scaled():
    assert visible_iou(TV, rectangle(80, 90, 320, 210), W, H) == pytest.approx(1 / 1.44)


def test_visible_iou_disjoint():
    assert visible_iou(TV, rectangle(400, 300, 500, 380), W, H) == 0.0


def test_visible_iou_ignores_area_outside_the_image():
    cut_off = rectangle(-100, 100, 300, 200)
    clamped = rectangle(0, 100, 300, 200)
    assert visible_iou(cut_off, clamped, W, H) == pytest.approx(1.0)


def test_visible_iou_quad_entirely_outside_image():
    assert visible_iou(rectangle(-300, 100, -100, 200), TV, W, H) == 0.0


def test_truncated_sides_uses_a_two_pixel_tolerance():
    assert set(truncated_sides(rectangle(-1, 10, 100, 100), W, H)) == set()
    assert set(truncated_sides(rectangle(-3, -3, W + 3, H + 3), W, H)) == {"bottom", "left", "right", "top"}
