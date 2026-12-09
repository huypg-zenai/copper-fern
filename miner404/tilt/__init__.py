"""Photo-matched whole-object +X viewpoint tilt post-generation package.

Clean-room Python 3 implementation (zero third-party dependencies required;
accepts Pillow Images and NumPy arrays when installed).

Credit:
    The post-hoc photo-matched whole-object +X tilt rule and border-ring
    elevation-matching pipeline idea are credited to the R9 leader team
    (`forge3d-r9tilt` / `TiltGilt/MeshHarbor`). All code in this package is
    independently authored from the measured rule specification.
"""

from ._image import ImageLike, RGBImage, decode_png, encode_png, load_image, resize_box
from .elevation import (
    PROBE_CONTRACT,
    PROBE_ELEVATIONS,
    ElevationFit,
    ElevationScore,
    ProbeRenderContract,
    elevation_fit,
    elevation_fit_detailed,
    split_probe_strip,
)
from .inject import DEFAULT_INJECT_CONFIG, InjectConfig, inject, strip_tilt
from .mask import PhotoMask, photo_mask
from .policy import DEFAULT_POLICY, TiltPolicy, tilt_angle

__all__ = [
    "DEFAULT_INJECT_CONFIG",
    "DEFAULT_POLICY",
    "ElevationFit",
    "ElevationScore",
    "ImageLike",
    "InjectConfig",
    "PROBE_CONTRACT",
    "PROBE_ELEVATIONS",
    "PhotoMask",
    "ProbeRenderContract",
    "RGBImage",
    "TiltPolicy",
    "decode_png",
    "elevation_fit",
    "elevation_fit_detailed",
    "encode_png",
    "inject",
    "load_image",
    "photo_mask",
    "resize_box",
    "split_probe_strip",
    "strip_tilt",
    "tilt_angle",
]
