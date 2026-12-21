"""Inscribed-rectangle croppers for warped photographs."""

from __future__ import annotations

from typing import Literal, Tuple

import cv2
import numpy as np

CropMode = Literal["keep_aspect", "max_area", "none"]
CropBox = Tuple[int, int, int, int]  # x0, y0, x1, y1


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    return mask.astype(bool)


def _integral(mask: np.ndarray) -> np.ndarray:
    return cv2.integral(mask.astype(np.uint8))


def _window_sums(integral: np.ndarray, height: int, width: int) -> np.ndarray:
    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def _rect_is_valid(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> bool:
    if x0 < 0 or y0 < 0 or x1 > mask.shape[1] or y1 > mask.shape[0] or x1 <= x0 or y1 <= y0:
        return False
    return bool(mask[y0:y1, x0:x1].all())


def largest_max_area_rectangle(mask: np.ndarray) -> CropBox:
    """Largest axis-aligned all-valid rectangle, regardless of aspect ratio."""
    valid = _as_bool_mask(mask)
    height, width = valid.shape
    if height == 0 or width == 0 or not valid.any():
        raise ValueError("Cannot crop an empty validity mask.")

    heights = np.zeros(width, dtype=np.int32)
    best = (0, 0, 0, 0, 0)  # area, x0, y0, x1, y1
    for row in range(height):
        heights = np.where(valid[row], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for col in range(width + 1):
            current = int(heights[col]) if col < width else 0
            start = col
            while stack and stack[-1][1] > current:
                left, hist_h = stack.pop()
                area = hist_h * (col - left)
                if area > best[0]:
                    best = (area, left, row - hist_h + 1, col, row + 1)
                start = left
            stack.append((start, current))

    _, x0, y0, x1, y1 = best
    if best[0] <= 0:
        raise ValueError("No valid inscribed rectangle found.")
    return _expand_rectangle(valid, x0, y0, x1, y1)


def _expand_rectangle(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> CropBox:
    height, width = mask.shape
    changed = True
    while changed:
        changed = False
        if x0 > 0 and mask[y0:y1, x0 - 1].all():
            x0 -= 1
            changed = True
        if x1 < width and mask[y0:y1, x1].all():
            x1 += 1
            changed = True
        if y0 > 0 and mask[y0 - 1, x0:x1].all():
            y0 -= 1
            changed = True
        if y1 < height and mask[y1, x0:x1].all():
            y1 += 1
            changed = True
    return int(x0), int(y0), int(x1), int(y1)


def _aspect_size(width: int, aspect: float) -> tuple[int, int]:
    height = max(1, int(round(width / aspect)))
    return width, height


def _best_position(valid_top_left: np.ndarray, rect_h: int, rect_w: int, canvas_h: int, canvas_w: int) -> tuple[int, int]:
    ys, xs = np.nonzero(valid_top_left)
    target_y = (canvas_h - rect_h) / 2.0
    target_x = (canvas_w - rect_w) / 2.0
    idx = int(np.argmin((ys - target_y) ** 2 + (xs - target_x) ** 2))
    return int(xs[idx]), int(ys[idx])


def largest_aspect_rectangle(mask: np.ndarray, aspect: float) -> CropBox:
    """Largest all-valid axis-aligned rectangle with width/height ≈ ``aspect``."""
    if aspect <= 0:
        raise ValueError(f"aspect must be positive, got {aspect}")
    valid = _as_bool_mask(mask)
    canvas_h, canvas_w = valid.shape
    if canvas_h == 0 or canvas_w == 0 or not valid.any():
        raise ValueError("Cannot crop an empty validity mask.")

    integral = _integral(valid)
    max_width = min(canvas_w, max(1, int(round(canvas_h * aspect))))
    lo, hi = 1, max_width
    best: CropBox | None = None

    while lo <= hi:
        mid = (lo + hi) // 2
        rect_w, rect_h = _aspect_size(mid, aspect)
        found = None
        if 1 <= rect_h <= canvas_h and rect_w <= canvas_w:
            sums = _window_sums(integral, rect_h, rect_w)
            hits = sums == (rect_w * rect_h)
            if np.any(hits):
                x0, y0 = _best_position(hits, rect_h, rect_w, canvas_h, canvas_w)
                found = (x0, y0, x0 + rect_w, y0 + rect_h)
        if found is not None:
            best = found
            lo = mid + 1
        else:
            hi = mid - 1

    if best is None:
        raise ValueError("No valid inscribed rectangle found for the requested aspect ratio.")

    # Height rounding can make validity non-monotonic, so grow a few pixels
    # past the binary-search result when a larger exact-aspect crop still fits.
    width = best[2] - best[0]
    grow_limit = min(canvas_w, width + 32)
    while width < grow_limit:
        next_w = width + 1
        rect_w, rect_h = _aspect_size(next_w, aspect)
        grown = None
        if 1 <= rect_h <= canvas_h and rect_w <= canvas_w:
            sums = _window_sums(integral, rect_h, rect_w)
            hits = sums == (rect_w * rect_h)
            if np.any(hits):
                x0, y0 = _best_position(hits, rect_h, rect_w, canvas_h, canvas_w)
                grown = (x0, y0, x0 + rect_w, y0 + rect_h)
        if grown is None:
            break
        best = grown
        width = next_w
    return best


def refine_aspect_rectangle(mask: np.ndarray, box: CropBox, aspect: float) -> CropBox:
    """Nudge a coarse aspect crop so the integer size matches ``aspect`` closely."""
    valid = _as_bool_mask(mask)
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    target_h = max(1, int(round(width / aspect)))
    if target_h != height and _rect_is_valid(valid, x0, y0, x0 + width, y0 + target_h):
        y1 = y0 + target_h
        height = target_h
    # Recenter vertically/horizontally by 1px steps while the rectangle stays valid.
    canvas_h, canvas_w = valid.shape
    improved = True
    steps = 0
    max_steps = canvas_h + canvas_w
    while improved and steps < max_steps:
        steps += 1
        improved = False
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        canvas_cx = canvas_w / 2.0
        canvas_cy = canvas_h / 2.0
        candidates = []
        if cx < canvas_cx:
            candidates.append((x0 + 1, y0, x1 + 1, y1))
        elif cx > canvas_cx:
            candidates.append((x0 - 1, y0, x1 - 1, y1))
        if cy < canvas_cy:
            candidates.append((x0, y0 + 1, x1, y1 + 1))
        elif cy > canvas_cy:
            candidates.append((x0, y0 - 1, x1, y1 - 1))
        for cand in candidates:
            if _rect_is_valid(valid, *cand):
                new_cx = (cand[0] + cand[2]) / 2.0
                new_cy = (cand[1] + cand[3]) / 2.0
                if (new_cx - canvas_cx) ** 2 + (new_cy - canvas_cy) ** 2 < (cx - canvas_cx) ** 2 + (
                    cy - canvas_cy
                ) ** 2:
                    x0, y0, x1, y1 = cand
                    improved = True
                    break
    return int(x0), int(y0), int(x1), int(y1)


def find_crop_box(
    mask: np.ndarray,
    crop_mode: CropMode = "keep_aspect",
    aspect: float | None = None,
) -> CropBox:
    """Return the crop rectangle for ``mask`` under the requested mode."""
    height, width = mask.shape[:2]
    if crop_mode == "none":
        return 0, 0, width, height
    if crop_mode == "max_area":
        return largest_max_area_rectangle(mask)
    if crop_mode == "keep_aspect":
        if aspect is None:
            raise ValueError("aspect is required when crop_mode='keep_aspect'")
        box = largest_aspect_rectangle(mask, aspect)
        return refine_aspect_rectangle(mask, box, aspect)
    raise ValueError(f"Unknown crop_mode: {crop_mode}")


def apply_crop(image: np.ndarray, box: CropBox) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1].copy()
