"""Geometry and rotation-convention tests that do not need GeoCalib weights."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from geocalib_straighten.geometry import (
    gravity_from_roll_pitch,
    leveling_homography,
    leveling_rotation,
    rotation_to_level,
)
from geocalib_straighten.warp import warp_to_level


def test_level_up_vector_is_identity_rotation():
    up = np.array([0.0, -1.0, 0.0])
    rotation = rotation_to_level(up)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-8)


def test_rotation_maps_up_vector_to_image_up():
    up = gravity_from_roll_pitch(np.deg2rad(8.0), np.deg2rad(-5.0))
    rotation = rotation_to_level(up)
    mapped = rotation @ up
    np.testing.assert_allclose(mapped, np.array([0.0, -1.0, 0.0]), atol=1e-7)
    assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7)


def test_strength_zero_is_identity_and_full_strength_levels():
    up = gravity_from_roll_pitch(np.deg2rad(12.0), np.deg2rad(4.0))
    np.testing.assert_allclose(leveling_rotation(up, strength=0.0), np.eye(3), atol=1e-8)
    full = leveling_rotation(up, strength=1.0)
    np.testing.assert_allclose(full @ up, np.array([0.0, -1.0, 0.0]), atol=1e-7)


def test_partial_strength_reduces_residual_tilt():
    up = gravity_from_roll_pitch(np.deg2rad(10.0), 0.0)
    full = leveling_rotation(up, 1.0)
    half = leveling_rotation(up, 0.5)
    target = np.array([0.0, -1.0, 0.0])
    residual_full = np.linalg.norm(full @ up - target)
    residual_half = np.linalg.norm(half @ up - target)
    residual_none = np.linalg.norm(up - target)
    assert residual_full < 1e-7
    assert residual_half < residual_none
    assert residual_half > residual_full


def test_homography_is_identity_for_level_camera():
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    H = leveling_homography(K, np.array([0.0, -1.0, 0.0]), strength=1.0)
    np.testing.assert_allclose(H / H[2, 2], np.eye(3), atol=1e-8)


def _draw_grid(width: int = 640, height: int = 480) -> np.ndarray:
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    for x in range(40, width, 40):
        cv2.line(image, (x, 0), (x, height - 1), (20, 20, 20), 2)
    for y in range(40, height, 40):
        cv2.line(image, (0, y), (width - 1, y), (20, 20, 20), 2)
    return image


def _mean_vertical_deviation(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=80, maxLineGap=8)
    assert lines is not None and len(lines) > 0
    segments = lines.reshape(-1, 4)
    deviations = []
    for x1, y1, x2, y2 in segments:
        dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
        if dy < dx:
            continue
        angle = abs(np.degrees(np.arctan2(dx, dy)))
        deviations.append(angle)
    assert deviations
    return float(np.median(deviations))


def test_warp_restores_vertical_lines_after_known_roll():
    width, height = 640, 480
    level = _draw_grid(width, height)
    K = np.array([[700.0, 0.0, width / 2], [0.0, 700.0, height / 2], [0.0, 0.0, 1.0]])
    roll = np.deg2rad(9.0)
    up = gravity_from_roll_pitch(roll, 0.0)

    # Simulate a rolled camera by applying the inverse leveling warp.
    rotation = rotation_to_level(up)
    inverse = K @ rotation.T @ np.linalg.inv(K)
    rolled = cv2.warpPerspective(level, inverse, (width, height), flags=cv2.INTER_LINEAR)

    before = _mean_vertical_deviation(rolled)
    straightened = warp_to_level(rolled, K, up, strength=1.0).image
    after = _mean_vertical_deviation(straightened)
    assert before > 4.0
    assert after < 1.5
    assert after < before


def test_strength_zero_warp_preserves_image():
    image = _draw_grid(320, 240)
    K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])
    up = gravity_from_roll_pitch(np.deg2rad(7.0), np.deg2rad(3.0))
    warped = warp_to_level(image, K, up, strength=0.0)
    assert warped.image.shape == image.shape
    # Lanczos identity resampling can differ by a couple of gray levels.
    assert np.mean(np.abs(warped.image.astype(np.int16) - image.astype(np.int16))) < 2.0


def test_invalid_strength_raises():
    with pytest.raises(ValueError):
        leveling_rotation(np.array([0.0, -1.0, 0.0]), strength=1.5)
