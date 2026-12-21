"""API, CLI, and GeoCalib smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from geocalib.misc import J_focal2fov, J_vecnorm
from geocalib_straighten.cli import build_parser, main
from geocalib_straighten.straightener import PhotoStraightener, straighten_file, straighten_image

DATA = Path(__file__).parent / "data" / "pinhole-church.jpg"


def test_geocalib_misc_imports_on_current_torch():
    import torch

    vec = torch.tensor([[0.0, -1.0, 0.0]])
    jacobian = J_vecnorm(vec)
    assert jacobian.shape[-2:] == (3, 3)
    fov_j = J_focal2fov(torch.tensor(1.2), torch.tensor(2.0))
    assert torch.isfinite(fov_j)


def test_cli_help_exits_cleanly():
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_module_help():
    completed = subprocess.run(
        [sys.executable, "-m", "geocalib_straighten.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "--crop-mode" in completed.stdout
    assert "keep_aspect" in completed.stdout


@pytest.fixture(scope="module")
def straightener() -> PhotoStraightener:
    return PhotoStraightener(device="cpu")


def test_python_api_and_cli_smoke(tmp_path: Path, straightener: PhotoStraightener):
    image = cv2.imread(str(DATA), cv2.IMREAD_COLOR)
    assert image is not None
    orig_h, orig_w = image.shape[:2]

    result = straightener.straighten(image, crop_mode="keep_aspect", camera_model="pinhole")
    assert result.image.ndim == 3
    assert result.image.shape[0] > 32 and result.image.shape[1] > 32
    out_h, out_w = result.image.shape[:2]
    assert abs((out_w / out_h) / (orig_w / orig_h) - 1.0) < 0.01
    assert np.isfinite(result.roll_deg) and np.isfinite(result.pitch_deg)

    api_image = straighten_image(image, straightener=straightener, crop_mode="max_area")
    assert api_image.ndim == 3

    out_file = tmp_path / "church_straight.jpg"
    file_result = straighten_file(DATA, out_file, straightener=straightener, quality=90)
    assert out_file.exists()
    written = cv2.imread(str(out_file), cv2.IMREAD_COLOR)
    assert written is not None
    assert written.shape == file_result.image.shape

    cli_out = tmp_path / "cli_out.jpg"
    code = main(
        [
            str(DATA),
            str(cli_out),
            "--device",
            "cpu",
            "--crop-mode",
            "keep_aspect",
            "--strength",
            "1.0",
            "--camera-model",
            "pinhole",
            "--quality",
            "90",
        ]
    )
    assert code == 0
    cli_image = cv2.imread(str(cli_out), cv2.IMREAD_COLOR)
    assert cli_image is not None
    cli_h, cli_w = cli_image.shape[:2]
    assert abs((cli_w / cli_h) / (orig_w / orig_h) - 1.0) < 0.01


def test_batch_cli(tmp_path: Path, straightener: PhotoStraightener):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    image = cv2.imread(str(DATA), cv2.IMREAD_COLOR)
    cv2.imwrite(str(in_dir / "a.jpg"), image)
    cv2.imwrite(str(in_dir / "b.jpg"), image)
    code = main([str(in_dir), str(out_dir), "--device", "cpu", "--crop-mode", "none"])
    assert code == 0
    assert (out_dir / "a.jpg").exists()
    assert (out_dir / "b.jpg").exists()
