# geocalib-straighten

End-to-end photograph straightening for real-estate and architectural images:

1. **Calibrate** roll, pitch, focal length, and optional radial distortion with [GeoCalib](https://github.com/cvg/GeoCalib).
2. **Warp** the photo with OpenCV so vertical lines stand plumb, using Lanczos interpolation and no generative fill.
3. **Crop** the largest clean rectangle, preserving the original aspect ratio by default.

This repository vendors the GeoCalib inference package (`geocalib/`) from [`cvg/GeoCalib`](https://github.com/cvg/GeoCalib) at commit `1dedb29f94fc11b896c5f572005978aeebccd67f`, including the upstream Apache 2.0 `LICENSE` and `LICENSE-WEIGHTS`. `geocalib/misc.py` includes a small compatibility fix so the package imports on PyTorch 2.x builds that removed `torch.jit.script`.

## Installation

CPU or GPU both work. Install a matching PyTorch build first if you need a specific CUDA wheel, then install this package.

```bash
# From a clone
git clone https://github.com/caitmelo/geocalib-straighten.git
cd geocalib-straighten
pip install -e .

# Directly from GitHub
pip install git+https://github.com/caitmelo/geocalib-straighten
```

GPU example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install git+https://github.com/caitmelo/geocalib-straighten
```

CPU-only example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/caitmelo/geocalib-straighten
```

The first calibration downloads the official GeoCalib weights from the upstream GitHub release.

## CLI

```bash
geocalib-straighten input.jpg output.jpg
```

Batch-process a directory:

```bash
geocalib-straighten ./photos ./straightened --crop-mode keep_aspect --strength 1.0
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--crop-mode` | `keep_aspect` | `keep_aspect` keeps the original aspect ratio, `max_area` keeps the largest clean rectangle, `none` keeps the full warped canvas |
| `--strength` | `1.0` | Correction amount in `[0.0, 1.0]` |
| `--camera-model` | `pinhole` | `pinhole` or `simple_radial` |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--quality` | `95` | JPEG/WebP quality |
| `--weights` | auto | Optional GeoCalib weights name or checkpoint path |

## Python API

```python
import cv2
from geocalib_straighten import PhotoStraightener, straighten_file, straighten_image

image = cv2.imread("listing.jpg")
straight = straighten_image(image)  # BGR ndarray, original aspect ratio

straighten_file("listing.jpg", "listing_straight.jpg", crop_mode="keep_aspect")

# Load GeoCalib once for a server or batch job
straightener = PhotoStraightener(device="auto")
for path in ["a.jpg", "b.jpg", "c.jpg"]:
    result = straightener.straighten_file(path, f"out/{path}")
    print(path, result.roll_deg, result.pitch_deg, result.focal_px)
```

`PhotoStraightener.straighten()` returns a `StraightenResult` with the cropped image, roll, pitch, focal length, crop box, and optional distortion coefficients.

## Pipeline details

- GeoCalib predicts the camera model and gravity/up vector from a single image.
- The warp uses `H = K R K^{-1}` with the verified rotation convention that maps the estimated up-vector onto image-up (`[0, -1, 0]`).
- Interpolation is `cv2.INTER_LANCZOS4`. Invalid warp borders stay empty and are removed by the crop; nothing is inpainted.
- `keep_aspect` searches for the largest inscribed axis-aligned rectangle whose width/height matches the source photo, with no black border pixels. The rectangle stays centered on the warped original image center so a downward-tilted shot keeps ceilings, windows, and upper walls instead of sliding onto the floor. The crop keeps native warped resolution, so the output pixel size can differ from the input while the aspect ratio stays the same.
- `simple_radial` undistorts with the recovered distortion before the leveling warp.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Credit and license

GeoCalib is the work of Alexander Veicht, Paul-Edouard Sarlin, Philipp Lindenberger, and Marc Pollefeys (ETH Zurich, ECCV 2024):

- Paper: [GeoCalib: Learning Single-image Calibration with Geometric Optimization](https://arxiv.org/pdf/2409.06704)
- Code: [https://github.com/cvg/GeoCalib](https://github.com/cvg/GeoCalib)

Please cite GeoCalib if you use this pipeline in research:

```bibtex
@inproceedings{veicht2024geocalib,
  title={GeoCalib: Learning Single-image Calibration with Geometric Optimization},
  author={Veicht, Alexander and Sarlin, Paul-Edouard and Lindenberger, Philipp and Pollefeys, Marc},
  booktitle={ECCV},
  year={2024}
}
```

The vendored GeoCalib source is licensed under Apache License 2.0 (`LICENSE`). Pretrained weights remain under `LICENSE-WEIGHTS` (CC BY 4.0). See `NOTICE` for attribution and the note about the PyTorch compatibility change.
