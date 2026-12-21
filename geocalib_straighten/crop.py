"""Inscribed-rectangle croppers for warped photographs."""

from __future__ import annotations

from typing import Literal, Tuple

import cv2
import numpy as np

CropMode = Literal["keep_aspect", "max_area", "none"]
CropBox = Tuple[int, int, int, int]  # x0, y0, x1, y1
Center = Tuple[float, float]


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


def resolve_crop_center(mask: np.ndarray, center: Center | None = None) -> Center:
    """Return a usable crop anchor, snapping to the nearest valid pixel if needed."""
    valid = _as_bool_mask(mask)
    canvas_h, canvas_w = valid.shape
    if center is None:
        ys, xs = np.nonzero(valid)
        if len(xs) == 0:
            return canvas_w / 2.0, canvas_h / 2.0
        return float(xs.mean()), float(ys.mean())

    cx = float(np.clip(center[0], 0.0, max(canvas_w - 1, 0)))
    cy = float(np.clip(center[1], 0.0, max(canvas_h - 1, 0)))
    ix, iy = int(round(cx)), int(round(cy))
    ix = min(max(ix, 0), canvas_w - 1)
    iy = min(max(iy, 0), canvas_h - 1)
    if valid[iy, ix]:
        return cx, cy

    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return cx, cy
    idx = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    return float(xs[idx]), float(ys[idx])


def _center_tolerance(canvas_h: int, canvas_w: int) -> tuple[float, float]:
    """Allowed crop-center drift from the warped original image center."""
    return max(8.0, 0.04 * canvas_w), max(8.0, 0.04 * canvas_h)


def _best_centered_position(
    hits: np.ndarray,
    rect_h: int,
    rect_w: int,
    cx: float,
    cy: float,
    canvas_h: int,
    canvas_w: int,
) -> tuple[int, int] | None:
    """Pick the valid placement whose rectangle center stays near ``(cx, cy)``."""
    ys, xs = np.nonzero(hits)
    if len(xs) == 0:
        return None
    rect_cx = xs + rect_w / 2.0
    rect_cy = ys + rect_h / 2.0
    tol_x, tol_y = _center_tolerance(canvas_h, canvas_w)
    close = (np.abs(rect_cx - cx) <= tol_x) & (np.abs(rect_cy - cy) <= tol_y)
    if not np.any(close):
        return None
    xs, ys = xs[close], ys[close]
    rect_cx = xs + rect_w / 2.0
    rect_cy = ys + rect_h / 2.0
    idx = int(np.argmin((rect_cx - cx) ** 2 + (rect_cy - cy) ** 2))
    return int(xs[idx]), int(ys[idx])


def _find_centered_box(
    integral: np.ndarray,
    canvas_h: int,
    canvas_w: int,
    width: int,
    aspect: float,
    cx: float,
    cy: float,
) -> CropBox | None:
    rect_w, rect_h = _aspect_size(width, aspect)
    if rect_h < 1 or rect_h > canvas_h or rect_w > canvas_w:
        return None
    sums = _window_sums(integral, rect_h, rect_w)
    hits = sums == (rect_w * rect_h)
    position = _best_centered_position(hits, rect_h, rect_w, cx, cy, canvas_h, canvas_w)
    if position is None:
        return None
    x0, y0 = position
    return x0, y0, x0 + rect_w, y0 + rect_h


def largest_aspect_rectangle(
    mask: np.ndarray, aspect: float, center: Center | None = None
) -> CropBox:
    """Largest same-aspect rectangle that stays centered on ``center``.

    Downward-tilted warps produce a valid trapezoid that is wider at the floor.
    Maximizing area alone slides the crop to that wide bottom edge. This search
    keeps the rectangle around the warped original image center so ceilings,
    windows, and upper walls stay in frame.
    """
    if aspect <= 0:
        raise ValueError(f"aspect must be positive, got {aspect}")
    valid = _as_bool_mask(mask)
    canvas_h, canvas_w = valid.shape
    if canvas_h == 0 or canvas_w == 0 or not valid.any():
        raise ValueError("Cannot crop an empty validity mask.")

    cx, cy = resolve_crop_center(valid, center)
    integral = _integral(valid)
    max_width = min(canvas_w, max(1, int(round(canvas_h * aspect))))
    lo, hi = 1, max_width
    best: CropBox | None = None

    while lo <= hi:
        mid = (lo + hi) // 2
        found = _find_centered_box(integral, canvas_h, canvas_w, mid, aspect, cx, cy)
        if found is not None:
            best = found
            lo = mid + 1
        else:
            hi = mid - 1

    if best is None:
        raise ValueError("No valid inscribed rectangle found for the requested aspect ratio.")

    # Height rounding can make validity non-monotonic, so grow a few pixels
    # past the binary-search result when a larger centered crop still fits.
    width = best[2] - best[0]
    grow_limit = min(canvas_w, width + 32)
    while width < grow_limit:
        next_w = width + 1
        grown = _find_centered_box(integral, canvas_h, canvas_w, next_w, aspect, cx, cy)
        if grown is None:
            break
        best = grown
        width = next_w
    return best


def refine_aspect_rectangle(
    mask: np.ndarray, box: CropBox, aspect: float, center: Center | None = None
) -> CropBox:
    """Nudge a coarse aspect crop so it stays centered and matches ``aspect``."""
    valid = _as_bool_mask(mask)
    cx, cy = resolve_crop_center(valid, center)
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    target_h = max(1, int(round(width / aspect)))
    if target_h != height and _rect_is_valid(valid, x0, y0, x0 + width, y0 + target_h):
        y1 = y0 + target_h
        height = target_h
    canvas_h, canvas_w = valid.shape
    improved = True
    steps = 0
    max_steps = canvas_h + canvas_w
    while improved and steps < max_steps:
        steps += 1
        improved = False
        rect_cx = (x0 + x1) / 2.0
        rect_cy = (y0 + y1) / 2.0
        candidates = []
        if rect_cx < cx:
            candidates.append((x0 + 1, y0, x1 + 1, y1))
        elif rect_cx > cx:
            candidates.append((x0 - 1, y0, x1 - 1, y1))
        if rect_cy < cy:
            candidates.append((x0, y0 + 1, x1, y1 + 1))
        elif rect_cy > cy:
            candidates.append((x0, y0 - 1, x1, y1 - 1))
        for cand in candidates:
            if not _rect_is_valid(valid, *cand):
                continue
            tol_x, tol_y = _center_tolerance(canvas_h, canvas_w)
            new_cx = (cand[0] + cand[2]) / 2.0
            new_cy = (cand[1] + cand[3]) / 2.0
            if abs(new_cx - cx) > tol_x or abs(new_cy - cy) > tol_y:
                continue
            if (new_cx - cx) ** 2 + (new_cy - cy) ** 2 < (rect_cx - cx) ** 2 + (rect_cy - cy) ** 2:
                x0, y0, x1, y1 = cand
                improved = True
                break
    return int(x0), int(y0), int(x1), int(y1)


def find_crop_box(
    mask: np.ndarray,
    crop_mode: CropMode = "keep_aspect",
    aspect: float | None = None,
    center: Center | None = None,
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
        box = largest_aspect_rectangle(mask, aspect, center=center)
        return refine_aspect_rectangle(mask, box, aspect, center=center)
    raise ValueError(f"Unknown crop_mode: {crop_mode}")


def apply_crop(image: np.ndarray, box: CropBox) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1].copy()
