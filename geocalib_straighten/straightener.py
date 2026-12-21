"""End-to-end GeoCalib + perspective straighten + auto-crop pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch

from geocalib_straighten.crop import CropMode, apply_crop, find_crop_box
from geocalib_straighten.warp import warp_to_level

CameraModel = Literal["pinhole", "simple_radial"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Pick CUDA, then MPS, then CPU when ``device`` is omitted or ``auto``."""
    if device is None or str(device) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Image is empty or could not be decoded.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _bgr_to_rgb_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    return tensor


def _weights_for_camera_model(camera_model: str) -> str:
    if camera_model == "pinhole":
        return "pinhole"
    if camera_model == "simple_radial":
        return "distorted"
    raise ValueError(
        f"Unsupported camera_model {camera_model!r}. Use 'pinhole' or 'simple_radial'."
    )


def _squeeze_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float64)
    return np.squeeze(array)


@dataclass
class StraightenResult:
    """Output of a single straighten pass."""

    image: np.ndarray
    roll_deg: float
    pitch_deg: float
    focal_px: float
    camera_model: str
    crop_mode: str
    strength: float
    crop_box: tuple[int, int, int, int]
    canvas_size: tuple[int, int]
    distortion: list[float] | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class PhotoStraightener:
    """Load GeoCalib once and straighten many photographs.

    Parameters
    ----------
    device:
        ``cuda``, ``cpu``, ``mps``, or ``auto`` (default).
    weights:
        Optional override for GeoCalib weights (``pinhole``, ``distorted``,
        or a checkpoint path). When omitted, pinhole jobs use the pinhole
        checkpoint and ``simple_radial`` jobs use the distorted checkpoint.
    """

    def __init__(
        self,
        device: str | torch.device | None = "auto",
        weights: str | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.weights_override = weights
        self._models: dict[str, Any] = {}

    def _model_for(self, camera_model: str):
        from geocalib import GeoCalib

        weights = self.weights_override or _weights_for_camera_model(camera_model)
        if weights not in self._models:
            model = GeoCalib(weights=weights)
            model = model.to(self.device)
            model.eval()
            self._models[weights] = model
        return self._models[weights]

    def calibrate(self, image_bgr: np.ndarray, camera_model: CameraModel = "pinhole") -> dict[str, Any]:
        """Run GeoCalib on a BGR image and return camera / gravity arrays."""
        image_bgr = _ensure_bgr(image_bgr)
        model = self._model_for(camera_model)
        tensor = _bgr_to_rgb_tensor(image_bgr).to(self.device)
        result = model.calibrate(tensor, camera_model=camera_model)
        camera = result["camera"]
        gravity = result["gravity"]
        roll, pitch = np.rad2deg(_squeeze_numpy(gravity.rp))
        K = _squeeze_numpy(camera.K)
        up = _squeeze_numpy(gravity.vec3d)
        distortion = None
        work = image_bgr
        if camera_model != "pinhole":
            undistorted = camera.undistort_image(tensor[None] if tensor.dim() == 3 else tensor)
            rgb = undistorted.squeeze().permute(1, 2, 0).detach().cpu().numpy()
            work = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if hasattr(camera, "dist"):
                distortion = _squeeze_numpy(camera.dist).reshape(-1).tolist()
            if hasattr(camera, "pinhole"):
                K = _squeeze_numpy(camera.pinhole().K)
        return {
            "K": K,
            "up": up,
            "roll_deg": float(np.asarray(roll).reshape(-1)[0]),
            "pitch_deg": float(np.asarray(pitch).reshape(-1)[0]),
            "focal_px": float(K[0, 0]),
            "image": work,
            "distortion": distortion,
            "raw": result,
        }

    def straighten(
        self,
        image_bgr: np.ndarray,
        *,
        strength: float = 1.0,
        camera_model: CameraModel = "pinhole",
        crop_mode: CropMode = "keep_aspect",
    ) -> StraightenResult:
        """Calibrate, warp, and crop a BGR photograph."""
        if camera_model not in ("pinhole", "simple_radial"):
            raise ValueError("camera_model must be 'pinhole' or 'simple_radial'")
        if crop_mode not in ("keep_aspect", "max_area", "none"):
            raise ValueError("crop_mode must be 'keep_aspect', 'max_area', or 'none'")
        if not 0.0 <= float(strength) <= 1.0:
            raise ValueError("strength must be in [0.0, 1.0]")

        image_bgr = _ensure_bgr(image_bgr)
        orig_h, orig_w = image_bgr.shape[:2]
        calib = self.calibrate(image_bgr, camera_model=camera_model)
        warped = warp_to_level(calib["image"], calib["K"], calib["up"], strength=float(strength))
        aspect = orig_w / orig_h
        crop_box = find_crop_box(
            warped.mask,
            crop_mode=crop_mode,
            aspect=aspect,
            center=warped.source_center,
        )
        cropped = apply_crop(warped.image, crop_box)
        return StraightenResult(
            image=cropped,
            roll_deg=calib["roll_deg"],
            pitch_deg=calib["pitch_deg"],
            focal_px=calib["focal_px"],
            camera_model=camera_model,
            crop_mode=crop_mode,
            strength=float(strength),
            crop_box=crop_box,
            canvas_size=warped.canvas_size,
            distortion=calib["distortion"],
        )

    def straighten_image(self, image_bgr: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Return only the straightened BGR image."""
        return self.straighten(image_bgr, **kwargs).image

    def straighten_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        quality: int = 95,
        **kwargs: Any,
    ) -> StraightenResult:
        """Straighten ``input_path`` and write the result to ``output_path``."""
        input_path = Path(input_path)
        output_path = Path(output_path)
        image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        result = self.straighten(image, **kwargs)
        write_image(output_path, result.image, quality=quality)
        return result


_DEFAULT_STRAIGHTENER: PhotoStraightener | None = None


def get_default_straightener(device: str | torch.device | None = "auto") -> PhotoStraightener:
    """Return a process-wide straightener, creating it on first use."""
    global _DEFAULT_STRAIGHTENER
    if _DEFAULT_STRAIGHTENER is None:
        _DEFAULT_STRAIGHTENER = PhotoStraightener(device=device)
    return _DEFAULT_STRAIGHTENER


def straighten_image(
    image_bgr: np.ndarray,
    *,
    straightener: PhotoStraightener | None = None,
    strength: float = 1.0,
    camera_model: CameraModel = "pinhole",
    crop_mode: CropMode = "keep_aspect",
    device: str | torch.device | None = "auto",
) -> np.ndarray:
    """Straighten a BGR image and return the cropped result."""
    worker = straightener or get_default_straightener(device=device)
    return worker.straighten_image(
        image_bgr,
        strength=strength,
        camera_model=camera_model,
        crop_mode=crop_mode,
    )


def straighten_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    straightener: PhotoStraightener | None = None,
    strength: float = 1.0,
    camera_model: CameraModel = "pinhole",
    crop_mode: CropMode = "keep_aspect",
    device: str | torch.device | None = "auto",
    quality: int = 95,
) -> StraightenResult:
    """Straighten an image file and write the result."""
    worker = straightener or get_default_straightener(device=device)
    return worker.straighten_file(
        input_path,
        output_path,
        strength=strength,
        camera_model=camera_model,
        crop_mode=crop_mode,
        quality=quality,
    )


def write_image(path: str | Path, image_bgr: np.ndarray, quality: int = 95) -> None:
    """Write a BGR image, using JPEG quality when the suffix is JPEG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 1, 100))]
    elif suffix == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif suffix == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(np.clip(quality, 1, 100))]
    ok = cv2.imwrite(str(path), image_bgr, params)
    if not ok:
        raise IOError(f"Failed to write image: {path}")


def iter_images(directory: str | Path) -> list[Path]:
    """List image files in a directory, sorted by name."""
    directory = Path(directory)
    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return files
