"""Command-line interface for GeoCalib photo straightening."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from geocalib_straighten.straightener import PhotoStraightener, iter_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geocalib-straighten",
        description=(
            "Straighten a photograph with GeoCalib camera calibration, "
            "an OpenCV perspective warp, and an automatic clean crop."
        ),
    )
    parser.add_argument("input", help="Input image path or directory")
    parser.add_argument("output", help="Output image path or directory")
    parser.add_argument(
        "--crop-mode",
        choices=("keep_aspect", "max_area", "none"),
        default="keep_aspect",
        help="Crop strategy after the warp (default: keep_aspect)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Correction strength in [0.0, 1.0] (default: 1.0)",
    )
    parser.add_argument(
        "--camera-model",
        choices=("pinhole", "simple_radial"),
        default="pinhole",
        help="GeoCalib camera model (default: pinhole)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cpu, cuda, or mps (default: auto)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG/WebP quality 1-100 (default: 95)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional GeoCalib weights: pinhole, distorted, or a checkpoint path",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.strength <= 1.0:
        raise SystemExit("--strength must be in [0.0, 1.0]")
    if not 1 <= args.quality <= 100:
        raise SystemExit("--quality must be in [1, 100]")


def _process_one(
    straightener: PhotoStraightener,
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    result = straightener.straighten_file(
        input_path,
        output_path,
        strength=args.strength,
        camera_model=args.camera_model,
        crop_mode=args.crop_mode,
        quality=args.quality,
    )
    print(
        f"{input_path} -> {output_path}  "
        f"roll={result.roll_deg:.2f}° pitch={result.pitch_deg:.2f}° "
        f"f={result.focal_px:.1f}px crop={result.image.shape[1]}x{result.image.shape[0]}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    input_path = Path(args.input)
    output_path = Path(args.output)
    straightener = PhotoStraightener(device=args.device, weights=args.weights)

    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        images = iter_images(input_path)
        if not images:
            raise SystemExit(f"No images found in {input_path}")
        for image_path in images:
            destination = output_path / image_path.name
            _process_one(straightener, image_path, destination, args)
        return 0

    if not input_path.is_file():
        raise SystemExit(f"Input not found: {input_path}")

    if output_path.is_dir() or str(args.output).endswith(("/", "\\")):
        output_path.mkdir(parents=True, exist_ok=True)
        destination = output_path / input_path.name
    else:
        destination = output_path
    _process_one(straightener, input_path, destination, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
