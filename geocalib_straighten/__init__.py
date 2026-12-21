"""GeoCalib photo straightening: calibrate, warp, and auto-crop."""

from geocalib_straighten.crop import find_crop_box, largest_aspect_rectangle, largest_max_area_rectangle
from geocalib_straighten.geometry import (
    gravity_from_roll_pitch,
    leveling_homography,
    leveling_rotation,
    rotation_to_level,
)
from geocalib_straighten.straightener import (
    PhotoStraightener,
    StraightenResult,
    straighten_file,
    straighten_image,
)
from geocalib_straighten.warp import warp_to_level

__version__ = "1.0.0"

__all__ = [
    "PhotoStraightener",
    "StraightenResult",
    "find_crop_box",
    "gravity_from_roll_pitch",
    "largest_aspect_rectangle",
    "largest_max_area_rectangle",
    "leveling_homography",
    "leveling_rotation",
    "rotation_to_level",
    "straighten_file",
    "straighten_image",
    "warp_to_level",
    "__version__",
]
