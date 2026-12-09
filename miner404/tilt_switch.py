"""B0-elm tilt switch. NOT part of the upstream elmhollow package.

plan.tilt == "b15" is not here: pipeline.fitted_last then builds the final module with the upstream's own
wrapper, lean included (chain_wrapper(fill, True, lean=True)); the chain renders stay without it.
plan.tilt == "flat": after the final module is fitted, render 5 probe views of it (elevations 0-40 degrees, one
request), fit the photo's foreground to them (tilt.elevation_fit), turn the fit into an angle (tilt.tilt_angle: 0.75 x
the matched elevation, at most plan.tilt_max degrees (15 or 22), 0 when the fit is weak) and wrap the
module so that, at run time, a LOW object only (height <= 0.5 x max(width, depth): the upstream's own "low" class, which
upstream tests strictly, < 0.5) is rotated about X by that angle and re-fitted to the box the plan's own fit uses
(plan.fill). A tall object is left as it was by the wrapper.
plan.tilt == "photo": the same probe renders and angle fit, capped at
plan.tilt_max (22), and the wrap uses the tilt package's own inject defaults: an object whose height is
at most 0.7 x max(width, depth) is rotated and re-fitted to the tool's box (fill 0.995); taller ones are left as they were.
The tilted module is kept only if it renders (the same FRONT_JUDGE check fitted_last uses); a refused render, the
renderer being unavailable after PatientRenderer's own waits, or any tilt-side error keeps the untilted module. That is
replay-safe: for a render with no saved outcome the official validator replays the miner under assumed infrastructure
failures (404-gen-subnet @47d21d0c validation-worker execution.py:217-262, render_recovery.py), while raising would make
the runtime re-run the whole prompt for an optional step. Model-exchange errors (WitnessError, ExchangePending; not
expected from a render) propagate as upstream's run() lets them. The tilt package (./tilt) is a
clean-room implementation (idea credited to the R9 team forge3d-r9tilt, see NOTICE.md)."""
from __future__ import annotations

import io

from PIL import Image
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from . import tilt as _tilt

FLAT_RATIO = 0.5  # the upstream's own "low" test: height under half the width or depth
MODES = ("flat", "photo")  # "photo" = inject(module, angle) with the tool's defaults
PROBE = RenderOptions(thetas=(0, 0, 0, 0, 0), phis=(0, -10, -20, -30, -40), img_size=256, gap=0, bg_color="ffffff",
                      lighting="neutral")
CHECK = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                      lighting="neutral")  # = pipeline.FRONT_JUDGE, the check fitted_last uses


def probe_tiles(sheet: bytes, options: RenderOptions = PROBE) -> list[Image.Image]:
    """The renderer lays n views out in ceil(sqrt(n)) columns, row by row, at (col, row) * (size + gap)."""
    image = Image.open(io.BytesIO(sheet)).convert("RGB")
    count, size, gap = len(options.thetas), options.img_size, options.gap
    cols = 1
    while cols * cols < count:
        cols += 1
    return [image.crop(((i % cols) * (size + gap), (i // cols) * (size + gap),
                        (i % cols) * (size + gap) + size, (i // cols) * (size + gap) + size)) for i in range(count)]


def angle_for(image: bytes, sheet: bytes, max_angle: int | None = None) -> int:
    """max_angle: the cap in degrees (None = the tool's default, 22)."""
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    mask = _tilt.photo_mask(photo)
    if not mask.valid:
        return 0
    return int(_tilt.tilt_angle(_tilt.elevation_fit(mask, probe_tiles(sheet)), max_angle=max_angle))


def tilted(image: bytes, source: str, renderer, mode: str, fill: float | None = None,
           max_angle: int | None = None) -> str:
    """-> the tilted module, or `source` unchanged (mode not in MODES, no angle, a refused render, a tilt-side error).
    fill: "flat" only: the plan's fit fill (box edge), so a tilted object fills the box as the untilted ones do;
    "photo" uses the tool's default box (0.995).
    max_angle: the plan's tilt cap (plan.tilt_max)."""
    if mode not in MODES:
        return source
    try:
        angle = angle_for(image, renderer.render(source, PROBE), max_angle)
        if angle <= 0:
            return source
        if mode == "flat":
            out = _tilt.inject(source, angle, max_height_ratio=FLAT_RATIO, box_fill=fill)
        else:  # "photo": the tool defaults (max_height_ratio 0.7, box_fill 0.995)
            out = _tilt.inject(source, angle)
        if out == source:
            return source
        renderer.render(out, CHECK)
        return out
    except (RenderRejected, RenderUnavailable):
        return source  # refused, or the renderer unreachable after PatientRenderer's waits: keep the finished module
    except (WitnessError, ExchangePending):
        raise  # model-exchange errors: as upstream run()
    except Exception:  # noqa: BLE001 - a tilt-side error must never cost the module
        return source
