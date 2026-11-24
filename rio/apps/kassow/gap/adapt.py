# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Real-cell adaptation of the GaP package's perception: a documented deviation from the sim policy.

On the real images of 2026-11-24 the unchanged ``insert_v2`` perception fails before any motion
(see ``~/gap_package/sim_corrections_2026-11-24/README.md``, items 4 and 6):

- ``perception.carton_mask`` prompts SAM 3.1 with a point at the carton prior's centre. That point
  lies where the tray's front wall hides the carton, and SAM returns the empty back pocket.
- ``look_bay.py`` prompts each wing at the top of an upright panel; the real wings lean, and the
  point falls next to the lowest one.

This module changes only how the masks are found; the pose fits, the plans and the motions are the
package's. Probed on the real images: the text prompt "brown product box" finds the carton (score
0.92), a point at 5 cm height finds the lowest wing (0.93).

- :func:`carton_mask` asks SAM by text first and keeps the instance that lies inside the region
  the carton can occupy (its outline over the whole tilt range); the package's own prompts are the
  fallback, with the same check.
- :func:`slot` is ``look_bay.py`` with prompt points at several heights on the wing and a check
  that the mask lies on the wing's design outline.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from loguru import logger
from scipy.ndimage import binary_dilation

CARTON_QUERIES = ("brown product box", "cardboard box")
MIN_SCORE = 0.6
"""SAM confidence a mask needs (the package accepts 0.5; the wrong pocket mask scored 0.56)."""
MIN_INSIDE = 0.6
"""Share of a mask that must lie in the region the object can occupy."""
REGION_MARGIN_PX = 12
WALL_PROMPT_Z = (0.05, 0.09, 0.13)
"""Heights on a wing (crate frame, m) to prompt at; the package uses 0.13 only."""


def _package() -> tuple[Any, Any, Any, Any]:
    """The package's ``perception``, ``vision``, ``calib`` and ``sam31`` (already imported by the run)."""
    perception = sys.modules["perception"]
    return perception, perception.vision, perception.calib, perception.sam31


def _inside(mask: np.ndarray, region: np.ndarray) -> float:
    return float((mask & region).sum()) / max(1, int(mask.sum()))


def carton_region(cam, calib, vision) -> np.ndarray:
    """Pixels the carton can cover in ``cam``: its outline over the tilt range, widened by a margin."""
    region = np.zeros(cam.shape, dtype=bool)
    for tilt in np.arange(calib.TILT_RANGE[0], calib.TILT_RANGE[1] + 1e-9, 2.0):
        region |= cam.silhouette(calib.carton_pose(tilt), vision.CARTON_HALF)
    return binary_dilation(region, iterations=REGION_MARGIN_PX)


def carton_mask(rgb, cam, prior, name: str = "carton"):
    """Drop-in for ``perception.carton_mask``: (mask, score) of the carton, text prompt first.

    Raises:
        RuntimeError: No prompt gave a confident mask inside the carton's region.
    """
    perception, vision, calib, sam31 = _package()
    region = carton_region(cam, calib, vision)
    tried = []
    for query in CARTON_QUERIES:
        for found in sam31.segment(rgb, query):
            inside = _inside(found["mask"], region)
            tried.append(f"{query!r} {found['score']:.2f}/{inside:.2f}")
            if found["score"] >= MIN_SCORE and inside >= MIN_INSIDE:
                perception.save(f"{name}_text", rgb, [found["mask"]])
                logger.info("real-cell adapt: carton by text {!r} score {:.2f} inside {:.2f}", query, found["score"], inside)
                return found["mask"], found["score"]
    mask, score = _package_carton_mask(rgb, cam, prior, name)
    inside = _inside(mask, region)
    if score < MIN_SCORE or inside < MIN_INSIDE:
        perception.save(f"{name}_REJECTED", rgb, [mask])
        raise RuntimeError(f"no carton mask passed (text: {tried}; point/box: {score:.2f}/{inside:.2f})")
    return mask, score


_ORIGINAL: dict[str, Any] = {}


def _package_carton_mask(rgb, cam, prior, name):
    return _ORIGINAL["carton_mask"](rgb, cam, prior, name=name)


def install() -> None:
    """Replace ``perception.carton_mask`` (used by ``look.py`` and ``refine.py``) by :func:`carton_mask`."""
    perception = sys.modules["perception"]
    if perception.carton_mask is not carton_mask:
        _ORIGINAL["carton_mask"] = perception.carton_mask
        setattr(perception, "carton_mask", carton_mask)  # noqa: B010  (a module attribute)
    logger.warning("REAL-CELL ADAPTATION active: carton by text prompt, bay walls by multi-height prompts")


def slot(ctx, space: int = 1) -> dict:
    """``look_bay.py`` with prompts at several heights on each wing and a check against its design outline."""
    perception, vision, calib, sam31 = _package()
    rgb, cam = perception.camera(ctx, "jev")
    walls, masks, report = [], [], []
    for strip in (space - 1, space):
        hinge, rot = vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip)
        design = binary_dilation(
            cam.silhouette(vision.panel_xform(hinge, rot), vision.PANEL_HALF), iterations=3 * REGION_MARGIN_PX
        )
        chosen = None
        for z in WALL_PROMPT_Z:
            pix = vision.project((hinge + rot.apply([0.136, 0, z]))[None], cam.t, cam.r, cam.K)[0]
            found = sam31.segment_prompted(rgb, points=[pix])
            if found and found[0]["score"] >= MIN_SCORE and _inside(found[0]["mask"], design) >= MIN_INSIDE:
                chosen = found[0]
                logger.info("real-cell adapt: wall {} at z={} score {:.2f}", strip, z, chosen["score"])
                break
        if chosen is None:
            perception.save(f"look_bay_jev_MISSED_{strip}", rgb, [])
            raise RuntimeError(f"SAM 3.1 found no wall of strip {strip} at heights {WALL_PROMPT_Z}")
        p, iou = vision.fit_wall(cam, chosen["mask"], calib.CRATE_P, calib.CRATE_R, strip)
        walls.append(vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip, *p))
        masks.append(chosen["mask"])
        report.append(
            {
                "strip": strip,
                "offset_mm": round(1000 * p[0], 1),
                "turn_deg": round(float(np.degrees(p[1])), 2),
                "iou": round(iou, 3),
                "score": round(chosen["score"], 2),
            }
        )
    perception.save("look_bay_jev", rgb, masks)
    gp, gr = vision.slot_goal(walls, calib.CRATE_P, calib.CRATE_R)
    n = calib.CRATE_NORMAL
    return {"goal": perception.se3(np.r_[gp, gr.as_quat()]), "normal": {"x": n[0], "y": n[1], "z": n[2]}, "walls": report}


OVERRIDES = {"insert/slot": slot}
"""Script nodes the adaptation replaces, by node path."""
