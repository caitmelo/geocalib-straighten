"""Rotation and homography helpers for leveling a calibrated photograph."""

from __future__ import annotations

import numpy as np

LEVEL_UP = np.array([0.0, -1.0, 0.0], dtype=np.float64)


def _as_vec3(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        raise ValueError("Gravity/up vector must be non-zero.")
    return vec / norm


def rotation_to_level(up: np.ndarray) -> np.ndarray:
    """Build the camera rotation that makes ``up`` align with image-up.

    ``up`` is GeoCalib's gravity vector in camera coordinates (OpenCV axes:
    +x right, +y down, +z forward). At rest the vector is ``[0, -1, 0]``.

    The returned matrix ``R`` maps old camera rays to the leveled camera:
    ``d_new = R @ d_old``. Rows of ``R`` are the new camera axes expressed in
    the original camera frame, matching the verified prototype convention.
    """
    up = _as_vec3(up)
    y_new = -up
    z_old = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_new = z_old - (z_old @ y_new) * y_new
    z_norm = np.linalg.norm(z_new)
    if z_norm < 1e-8:
        # Camera is looking nearly straight along gravity; pick a fallback axis.
        fallback = np.array([0.0, 0.0, 1.0] if abs(y_new[2]) < 0.9 else [1.0, 0.0, 0.0])
        z_new = fallback - (fallback @ y_new) * y_new
        z_norm = np.linalg.norm(z_new)
    z_new /= z_norm
    x_new = np.cross(y_new, z_new)
    x_new /= np.linalg.norm(x_new)
    z_new = np.cross(x_new, y_new)
    z_new /= np.linalg.norm(z_new)
    return np.stack([x_new, y_new, z_new], axis=0)


def interpolate_up(up: np.ndarray, strength: float) -> np.ndarray:
    """Rotate ``up`` toward the leveled up-vector by ``strength`` in ``[0, 1]``."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")
    up = _as_vec3(up)
    if strength <= 0.0:
        return up
    if strength >= 1.0:
        return LEVEL_UP.copy()


    target = LEVEL_UP
    cosine = float(np.clip(up @ target, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-10:
        return target.copy()

    axis = np.cross(up, target)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-10:
        # 180-degree case: rotate around camera x.
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = axis / axis_norm

    theta = angle * strength
    kx, ky, kz = axis
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    rot = np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    return _as_vec3(rot @ up)


def leveling_rotation(up: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Return the rotation that applies a fractional leveling correction."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")
    if strength <= 0.0:
        return np.eye(3, dtype=np.float64)
    # Full strength levels the measured up-vector. Partial strength first
    # rotates that vector toward image-up, then levels the residual tilt,
    # matching the verified prototype convention.
    residual_up = up if strength >= 1.0 else interpolate_up(up, strength)
    return rotation_to_level(residual_up)


def leveling_homography(K: np.ndarray, up: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Homography ``H = K R K^{-1}`` that levels the image in pixel space."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    rotation = leveling_rotation(up, strength=strength)
    return K @ rotation @ np.linalg.inv(K)


def gravity_from_roll_pitch(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """GeoCalib up-vector from roll/pitch, matching ``Gravity.from_rp``."""
    sr, cr = np.sin(roll_rad), np.cos(roll_rad)
    sp, cp = np.sin(pitch_rad), np.cos(pitch_rad)
    return _as_vec3(np.array([-sr * cp, -cr * cp, sp], dtype=np.float64))
