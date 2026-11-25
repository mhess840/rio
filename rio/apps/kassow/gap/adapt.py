# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Real-cell adaptation of the GaP package's perception: a documented deviation from the sim policy.

On the real images of 2026-11-24 the unchanged ``insert_v2`` perception fails before any motion
(see ``~/gap_package/sim_corrections_2026-11-24/README.md``, items 4 and 6):

- ``perception.carton_mask`` prompts SAM 3.1 with a point at the carton prior's centre. That point
  lies where the tray's front wall hides the carton, and SAM returns the empty back pocket.
- ``look_bay.py`` prompts each wing at the top of an upright panel; the real wings lean, and the
  point falls next to the lowest one.

This module changes how the masks are found and, since run 2 (a finger caught the tray's rim), where
the carton is pinched and how wide the jaws open; the pose fits and the motions are the package's.
Probed on the real images: the text prompt "brown product box" finds the carton (score 0.92), a point
at 5 cm height finds the lowest wing (0.93).

- :func:`carton_mask` asks SAM by text only and keeps the instance that lies inside the region the
  carton can occupy (its outline over the whole tilt range, grown by 3 cm). The package's point prompt
  is no fallback: it returned the empty pocket (overview) and the foam stopper (wrist).
- :func:`slot` is ``look_bay.py`` with prompt points near the wing's hinge first, and a check that the
  mask lies where the wing can be when it is turned by up to +-10 deg at its fold.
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
REGION_MARGIN_M = 0.03
"""The carton box is grown by this before it is projected: model error of the tray and the carton's rest."""
WALL_PROMPTS = ((0.03, 0.06), (0.045, 0.06), (0.03, 0.03), (0.136, 0.05), (0.136, 0.09))
"""Points on a wing to prompt at, (out from the hinge, height) in m; the package uses (0.136, 0.13) only.
Near the hinge a wing turned by +-10 deg moves only a few mm; further out the turned wings cross in the
jev image and a prompt picks the neighbour (run 3, 2026-11-24)."""
WING_TURN_DEG = 10.0
"""How far a wing may be turned at its fold (protocol: +-10 deg)."""


def _package() -> tuple[Any, Any, Any, Any]:
    """The package's ``perception``, ``vision``, ``calib`` and ``sam31`` (already imported by the run)."""
    perception = sys.modules["perception"]
    return perception, perception.vision, perception.calib, perception.sam31


def _inside(mask: np.ndarray, region: np.ndarray) -> float:
    return float((mask & region).sum()) / max(1, int(mask.sum()))


def carton_region(cam, calib, vision) -> np.ndarray:
    """Pixels the carton can cover in ``cam``: its outline over the tilt range, the box grown by ``REGION_MARGIN_M``.

    The margin is in metres, so it means the same in the far overview view and in the close wrist view.
    """
    region = np.zeros(cam.shape, dtype=bool)
    half = np.asarray(vision.CARTON_HALF) + REGION_MARGIN_M
    for tilt in np.arange(calib.TILT_RANGE[0], calib.TILT_RANGE[1] + 1e-9, 2.0):
        region |= cam.silhouette(calib.carton_pose(tilt), half)
    return region


def carton_mask(rgb, cam, prior, name: str = "carton"):
    """Drop-in for ``perception.carton_mask``: (mask, score) of the carton, by text prompt only.

    The package's point prompt is not used as a fallback: on the real cell it returned the tray's empty
    pocket (overview) and the foam stopper behind the carton (wrist, 2026-11-24). ``refine.py`` keeps the
    overview estimate when this raises; ``look.py`` stops the graph before any motion.

    Raises:
        RuntimeError: No text prompt gave a confident mask inside the carton's region.
    """
    del prior
    perception, vision, calib, sam31 = _package()
    region = carton_region(cam, calib, vision)
    tried = []
    for query in CARTON_QUERIES:
        for k, found in enumerate(sam31.segment(rgb, query)):
            inside = _inside(found["mask"], region)
            tried.append(f"{query!r} #{k} {found['score']:.2f}/{inside:.2f}")
            perception.save(f"{name}_candidate_{query.replace(' ', '_')}_{k}", rgb, [found["mask"]])
            if found["score"] >= MIN_SCORE and inside >= MIN_INSIDE:
                perception.save(f"{name}_text", rgb, [found["mask"]])
                logger.info("real-cell adapt: carton by text {!r} score {:.2f} inside {:.2f}", query, found["score"], inside)
                return found["mask"], found["score"]
    perception.save(f"{name}_MISSED", rgb, [region])
    raise RuntimeError(f"no carton mask by text (score/inside: {tried or 'nothing found'})")


def install() -> None:
    """Replace ``perception.carton_mask`` (used by ``look.py`` and ``refine.py``) by :func:`carton_mask`."""
    perception = sys.modules["perception"]
    setattr(perception, "carton_mask", carton_mask)  # noqa: B010  (a module attribute)
    logger.warning("REAL-CELL ADAPTATION active: carton by text prompt, bay walls by multi-height prompts, higher grasp")


def slot(ctx, space: int = 1) -> dict:
    """``look_bay.py`` with prompts at several heights on each wing and a check against its design outline."""
    perception, vision, calib, sam31 = _package()
    rgb, cam = perception.camera(ctx, "jev")
    walls, masks, report = [], [], []
    for strip in (space - 1, space):
        hinge, rot = vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip)
        region = np.zeros(cam.shape, dtype=bool)
        for turn in np.radians(np.arange(-WING_TURN_DEG, WING_TURN_DEG + 1e-9, 2.5)):
            h, r = vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip, 0.0, turn)
            region |= cam.silhouette(vision.panel_xform(h, r), vision.PANEL_HALF)
        region = binary_dilation(region, iterations=8)
        chosen = None
        for out, z in WALL_PROMPTS:
            pix = vision.project((hinge + rot.apply([out, 0, z]))[None], cam.t, cam.r, cam.K)[0]
            found = sam31.segment_prompted(rgb, points=[pix])
            if found and found[0]["score"] >= MIN_SCORE and _inside(found[0]["mask"], region) >= MIN_INSIDE:
                chosen = found[0]
                logger.info("real-cell adapt: wall {} at ({}, {}) score {:.2f}", strip, out, z, chosen["score"])
                break
        if chosen is None:
            perception.save(f"look_bay_jev_MISSED_{strip}", rgb, [])
            raise RuntimeError(f"SAM 3.1 found no wall of strip {strip} at {WALL_PROMPTS}")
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


GRASP_BELOW_TOP_M = 0.004
"""The pinch's TCP below the carton's top edge. The package's grasp (``plan_grasp.GRASP``) is 18 mm below it;
in run 2 (2026-11-24) the lower finger then caught the tray's front rim."""
OPEN_WIDTH_M = 0.040
"""Jaw distance for the approach. The package opens to 63 mm (``fraction_closed`` 0.34) for a 24 mm carton,
which puts the lower jaw 17 mm below the TCP on the tilted approach."""


def raise_grasp() -> Any:
    """Move ``plan_grasp.GRASP`` up the carton so the TCP is ``GRASP_BELOW_TOP_M`` under the top edge.

    ``plan_insert.py`` imports ``GRASP`` from the same module, so the insertion keeps using the carton's
    real place in the hand. Returns the patched module.
    """
    import plan_grasp  # ty: ignore[unresolved-import]  # the package's, from the scripts folder

    perception, vision, _, _ = _package()
    del perception
    position, quat = plan_grasp.GRASP
    top = float(vision.CARTON_HALF[2])
    plan_grasp.GRASP = ([position[0], position[1], top - GRASP_BELOW_TOP_M], quat)
    logger.warning(
        "real-cell adapt: grasp {:.1f} mm below the top edge (package: {:.1f} mm), approach opening {:.0f} mm",
        1000 * GRASP_BELOW_TOP_M,
        1000 * (top - position[2]),
        1000 * OPEN_WIDTH_M,
    )
    return plan_grasp


def overrides() -> dict[str, Any]:
    """Node overrides of the adaptation, by node path (call after :func:`install`)."""
    plan_grasp = raise_grasp()
    return {
        "insert/slot": slot,
        "grasp/plan_coarse": plan_grasp.run,
        "grasp/plan": plan_grasp.run,
        "grasp/open": {"width_m": OPEN_WIDTH_M, "settle_steps": 10},
    }
