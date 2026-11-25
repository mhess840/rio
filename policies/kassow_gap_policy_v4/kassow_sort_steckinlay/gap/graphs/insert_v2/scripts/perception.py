"""Shared perception helpers for this graph's scripts: cameras from robot.get_observation, SAM 3.1, RGB fits."""
import os
import sys
from pathlib import Path

import numpy as np

# $KASSOW_TWIN (the runners set it), else four levels above this file (gap/graphs/<graph>/scripts).
GAP = Path(os.environ.get("KASSOW_TWIN", str(Path(__file__).resolve().parents[4]))) / "gap"
if str(GAP) not in sys.path:
    sys.path.insert(0, str(GAP))

import calib  # noqa: E402
import sam31  # noqa: E402
import vision  # noqa: E402

DEBUG = Path(os.environ.get("KASSOW_PERCEPTION_DIR", str(GAP.parent / "run" / "perception")))


def camera(ctx, name: str):
    """(rgb uint8[H, W, 3], vision.Camera) of one camera, rendered now."""
    obs = ctx.tool("robot.get_observation")
    frame = next(c for c in obs["cameras"] if c["name"] == name)
    rgb = np.asarray(frame["rgb"])[..., :3].astype(np.uint8)
    return rgb, vision.Camera(frame["pose"], frame["intrinsics"], rgb.shape[:2])


def save(name: str, rgb, masks=()):
    try:
        from PIL import Image
        DEBUG.mkdir(parents=True, exist_ok=True)
        vis = rgb.astype(float)
        for k, m in enumerate(masks):
            c = np.array([(255, 60, 60), (60, 120, 255), (60, 200, 60)][k % 3])
            vis[m] = 0.45 * vis[m] + 0.55 * c
        Image.fromarray(vis.astype(np.uint8)).save(DEBUG / f"{name}.png")
        for k, m in enumerate(masks):
            np.save(DEBUG / f"{name}_mask{k}.npy", m)
    except Exception:
        pass


def carton_mask(rgb, cam, prior, name="carton", min_score=0.6, min_inside=0.7):
    """SAM 3.1 mask of the carton expected near ``prior``.

    Prompts at the carton's upper part, which stands above the tray rim at every tilt (its centre can be hidden
    by the tray's front wall, where SAM then returned the empty pocket; sim_corrections #6), else a box prompt
    around its projected outline. A mask counts only with score >= min_score and with at least min_inside of
    its pixels inside the carton's projected outline over the tilt range. Raises if nothing passes; the image is
    saved either way (run/perception)."""
    h, w = rgb.shape[:2]
    rot = vision.R.from_quat(np.asarray(prior)[3:7])
    upper = np.asarray(prior)[:3] + rot.apply([0.0, 0.0, 0.045])
    pix = vision.project(upper[None], cam.t, cam.r, cam.K)[0]
    # Where the carton can be: its outline at every tilt of the range, a little dilated.
    # Only what the camera can see of it: the tray's walls in front are tested per pixel (vision.box_depth).
    # ``reach`` (whole outline) decides whether a mask is the carton, as before; ``visible`` (what the camera can
    # see of it, the tray's walls tested per pixel) is what an accepted mask is clipped to.
    reach = np.zeros((h, w), bool)
    visible = np.zeros((h, w), bool)
    occ = np.full((h, w), np.inf)
    for oxf, ohalf in calib.tray_walls():
        occ = np.minimum(occ, vision.box_depth(cam, oxf, ohalf, 1.0))
    for tilt in np.linspace(*calib.TILT_RANGE, 9):
        depth = vision.box_depth(cam, calib.carton_pose(tilt), vision.CARTON_HALF, 1.0)
        reach |= np.isfinite(depth)
        visible |= np.isfinite(depth) & (depth < occ)
    from scipy.ndimage import binary_dilation
    reach = binary_dilation(reach, iterations=8)
    visible = binary_dilation(visible, iterations=8)
    tries = []
    if 0 <= pix[0] < w and 0 <= pix[1] < h:
        tries.append(("point", dict(points=[pix])))
    corners = vision.project(vision.box_corners(prior, vision.CARTON_HALF), cam.t, cam.r, cam.K)
    lo, hi = np.clip(corners.min(0), 0, [w - 1, h - 1]), np.clip(corners.max(0), 0, [w - 1, h - 1])
    if (hi - lo).min() > 4:
        tries.append(("box", dict(box=(lo[0], lo[1], hi[0], hi[1]))))
    seen = []
    for kind, prompt in tries:
        for f in sam31.segment_prompted(rgb, **prompt):
            inside = float(np.count_nonzero(f["mask"] & reach)) / max(1, int(f["mask"].sum()))
            seen.append((kind, round(f["score"], 2), round(inside, 2)))
            if f["score"] >= min_score and inside >= min_inside:
                mask = f["mask"] & visible  # real run 20261125_130126: the mask ran down into the black tray wall
                save(f"{name}_{kind}", rgb, [mask])
                return mask, f["score"]
    save(f"{name}_MISSED", rgb, [])
    raise RuntimeError(f"SAM 3.1 found no carton near {pix.round()}: (prompt, score, share inside) {seen}")


def se3(xform) -> dict:
    x = np.asarray(xform, float)
    return {"position": {"x": x[0], "y": x[1], "z": x[2]}, "rotation": {"w": x[6], "x": x[3], "y": x[4], "z": x[5]}}
