"""Tilt angle calculation and gating policy.

Implements the photo-matched viewpoint tilt rule:
    angle = min(max_angle, round(share * elevation))
gated by:
    fit >= min_fit, gain >= min_gain, elevation >= min_elevation
with default parameters (share=0.75, min_elevation=10, max_angle=22,
min_fit=0.5, min_gain=0.03, max_height_ratio=0.7, box_fill=0.995).

Credit: post-hoc photo-matched viewpoint tilt idea from the R9 leader team
(and TiltGilt/MeshHarbor); clean-room implementation from the measured rule.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class TiltPolicy:
    """Exposed gates and geometry parameters for whole-object viewpoint tilt."""

    share: float = 0.75
    min_elevation: int = 10
    max_angle: int = 22
    min_fit: float = 0.5
    min_gain: float = 0.03
    max_height_ratio: float = 0.7
    box_fill: float = 0.995

    def __post_init__(self) -> None:
        if not (0.0 < self.share <= 1.0):
            raise ValueError(f"share must be in (0, 1], got {self.share}")
        if self.min_elevation < 0:
            raise ValueError(f"min_elevation must be >= 0, got {self.min_elevation}")
        if self.max_angle < 0:
            raise ValueError(f"max_angle must be >= 0, got {self.max_angle}")
        if not (0.0 <= self.min_fit <= 1.0):
            raise ValueError(f"min_fit must be in [0, 1], got {self.min_fit}")
        if self.min_gain < 0.0:
            raise ValueError(f"min_gain must be >= 0, got {self.min_gain}")
        if not (0.0 < self.max_height_ratio <= 2.0):
            raise ValueError(f"max_height_ratio must be in (0, 2], got {self.max_height_ratio}")
        if not (0.5 <= self.box_fill < 1.0):
            raise ValueError(f"box_fill must be in [0.5, 1.0), got {self.box_fill}")


DEFAULT_POLICY = TiltPolicy()


def tilt_angle(
    elevation: int | float | Any,
    fit: float | None = None,
    gain: float | None = None,
    *,
    policy: TiltPolicy = DEFAULT_POLICY,
    min_fit: float | None = None,
    min_gain: float | None = None,
    min_elevation: int | float | None = None,
    share: float | None = None,
    max_angle: int | None = None,
) -> int:
    """Compute the integer tilt angle (degrees about +X) from an elevation fit.

    Accepts either three positional values ``(elevation, fit, gain)`` or a single
    3-element tuple / ``ElevationFit`` object as the first argument.

    Returns 0 when any gate fails or any input is non-finite.
    """
    if fit is None and gain is None and isinstance(elevation, tuple) and len(elevation) == 3:
        elev_val, fit_val, gain_val = elevation
    elif fit is not None and gain is not None:
        elev_val, fit_val, gain_val = elevation, fit, gain
    else:
        raise TypeError(
            "tilt_angle expects (elevation, fit, gain) or a single (elevation, fit, gain) tuple"
        )

    if elev_val is None or fit_val is None or gain_val is None:
        return 0

    try:
        elev_f = float(elev_val)
        fit_f = float(fit_val)
        gain_f = float(gain_val)
    except (TypeError, ValueError):
        return 0

    if not (math.isfinite(elev_f) and math.isfinite(fit_f) and math.isfinite(gain_f)):
        return 0

    eff_min_fit = policy.min_fit if min_fit is None else float(min_fit)
    eff_min_gain = policy.min_gain if min_gain is None else float(min_gain)
    eff_min_elev = policy.min_elevation if min_elevation is None else float(min_elevation)
    eff_share = policy.share if share is None else float(share)
    eff_max_angle = policy.max_angle if max_angle is None else int(max_angle)

    if fit_f < eff_min_fit or gain_f < eff_min_gain or elev_f < eff_min_elev:
        return 0

    raw_angle = round(eff_share * elev_f)
    if raw_angle <= 0:
        return 0
    return min(eff_max_angle, int(raw_angle))
