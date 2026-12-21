"""Perspective warp that levels a photograph from calibrated intrinsics."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from geocalib_straighten.geometry import leveling_homography

LANCZOS = cv2.INTER_LANCZOS4
MASK_ERODE = 5


@dataclass(frozen=True)
class WarpResult:
    image: np.ndarray
    mask: np.ndarray
    homography: np.ndarray
    canvas_size: tuple[int, int]
    source_center: tuple[float, float]


def warp_to_level(
    image_bgr: np.ndarray,
    K: np.ndarray,
    up: np.ndarray,
    strength: float = 1.0,
    interpolation: int = LANCZOS,
) -> WarpResult:
    """Warp ``image_bgr`` so vertical structure stands plumb.

    The output canvas is the axis-aligned bounding box of the warped corners.
    A nearest-neighbor validity mask marks pixels that came from the source.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected a BGR image with shape (H, W, 3), got {image_bgr.shape}")

    height, width = image_bgr.shape[:2]
    homography = leveling_homography(K, up, strength=strength)

    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)
    warped_corners = cv2.perspectiveTransform(corners[None], homography)[0]
    min_xy = warped_corners.min(axis=0)
    max_xy = warped_corners.max(axis=0)
    translation = np.array(
        [[1.0, 0.0, -min_xy[0]], [0.0, 1.0, -min_xy[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    canvas_h = translation @ homography
    out_w = max(1, int(np.ceil(max_xy[0] - min_xy[0])))
    out_h = max(1, int(np.ceil(max_xy[1] - min_xy[1])))

    warped = cv2.warpPerspective(
        image_bgr,
        canvas_h,
        (out_w, out_h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    mask = cv2.warpPerspective(
        np.full((height, width), 255, dtype=np.uint8),
        canvas_h,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if MASK_ERODE > 1:
        kernel = np.ones((MASK_ERODE, MASK_ERODE), dtype=np.uint8)
        mask = cv2.erode(mask, kernel)

    source_center = cv2.perspectiveTransform(
        np.array([[[width / 2.0, height / 2.0]]], dtype=np.float64),
        canvas_h,
    )[0, 0]

    return WarpResult(
        image=warped,
        mask=mask,
        homography=canvas_h,
        canvas_size=(out_w, out_h),
        source_center=(float(source_center[0]), float(source_center[1])),
    )
