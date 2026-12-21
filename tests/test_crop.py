"""Inscribed-rectangle crop tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from geocalib_straighten.crop import (
    apply_crop,
    find_crop_box,
    largest_aspect_rectangle,
    largest_max_area_rectangle,
)
from geocalib_straighten.geometry import gravity_from_roll_pitch
from geocalib_straighten.warp import warp_to_level


def _assert_zero_invalid(mask: np.ndarray, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    crop = mask[y0:y1, x0:x1]
    assert crop.size > 0
    assert np.all(crop > 0)


def test_max_area_rectangle_on_axis_aligned_mask():
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[10:70, 15:90] = 255
    box = largest_max_area_rectangle(mask)
    assert box == (15, 10, 90, 70)
    _assert_zero_invalid(mask, box)


def test_keep_aspect_preserves_ratio_and_stays_inside_mask():
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[20:280, 30:370] = 255
    aspect = 400 / 300
    box = largest_aspect_rectangle(mask, aspect)
    _assert_zero_invalid(mask, box)
    width = box[2] - box[0]
    height = box[3] - box[1]
    assert abs((width / height) / aspect - 1.0) < 0.01
    # Integer pixel sizes can miss the exact ratio by about one pixel.
    assert abs(width * 300 - height * 400) <= 2 * 400


def test_keep_aspect_crop_after_warp_has_no_black_border():
    orig_h, orig_w = 300, 400
    image = np.full((orig_h, orig_w, 3), 180, dtype=np.uint8)
    cv2.rectangle(image, (40, 30), (360, 270), (40, 90, 160), -1)
    K = np.array([[420.0, 0.0, orig_w / 2], [0.0, 420.0, orig_h / 2], [0.0, 0.0, 1.0]])
    up = gravity_from_roll_pitch(np.deg2rad(7.0), np.deg2rad(-4.0))
    warped = warp_to_level(image, K, up, strength=1.0)

    box = find_crop_box(warped.mask, crop_mode="keep_aspect", aspect=orig_w / orig_h)
    _assert_zero_invalid(warped.mask, box)
    crop = apply_crop(warped.image, box)
    crop_mask = apply_crop(warped.mask, box)
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert np.all(crop_mask > 0)
    # The synthetic source has no true black pixels, so a clean crop cannot
    # contain the warp's black exterior.
    assert not np.any(np.all(crop == 0, axis=2))
    width, height = crop.shape[1], crop.shape[0]
    assert abs((width / height) / (orig_w / orig_h) - 1.0) < 0.01


def test_crop_mode_none_returns_full_canvas():
    mask = np.ones((50, 70), dtype=np.uint8) * 255
    assert find_crop_box(mask, crop_mode="none") == (0, 0, 70, 50)


def test_max_area_mode_can_change_aspect_ratio():
    mask = np.zeros((120, 200), dtype=np.uint8)
    mask[10:110, 20:180] = 255
    box = find_crop_box(mask, crop_mode="max_area")
    _assert_zero_invalid(mask, box)
    width, height = box[2] - box[0], box[3] - box[1]
    assert width == 160 and height == 100


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        largest_max_area_rectangle(np.zeros((10, 10), dtype=np.uint8))
