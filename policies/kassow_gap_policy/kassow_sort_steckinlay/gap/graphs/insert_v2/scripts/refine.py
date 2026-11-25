"""The carton's tilt from the wrist camera at the view pose (view_pose.py), which sees the carton's large face whole.

The wrist view alone decides when its silhouette fits well (IoU >= WRIST_IOU); otherwise both views are fitted
together, and a result more than MAX_DISAGREE_DEG from the overview is not taken (the overview estimate stays)."""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perception as P  # noqa: E402

MAX_DISAGREE_DEG = 5.0  # the tilt the task needs (user, 2026-11-25)
WRIST_IOU = 0.6  # the wrist view alone is trusted from this silhouette fit on


class Output(TypedDict):
    carton: dict
    tilt_deg: float
    score: float
    iou: float
    used_wrist: bool


def run(ctx: NodeContext, coarse: dict, coarse_tilt: float = 0.0) -> Output:
    np = P.np
    rgb, wcam = P.camera(ctx, "wrist")
    prior = P.calib.carton_prior()
    start = np.r_[[coarse["position"][k] for k in "xyz"], [coarse["rotation"][k] for k in "xyzw"]]
    try:
        wmask, score = P.carton_mask(rgb, wcam, start, name="refine_wrist")  # prompt where the overview fit put it
    except RuntimeError as exc:
        # The wrist view adds accuracy; without it the overview fit (look.py) is the estimate.
        print(f"refine: {exc}; keeping the overview estimate", flush=True)
        return {"carton": coarse, "tilt_deg": float(coarse_tilt), "score": 0.0, "iou": 0.0, "used_wrist": False}
    ov = np.load(P.DEBUG / "overview_pose.npy")
    ocam = P.vision.Camera({"position": dict(zip("xyz", ov[:3])), "rotation": dict(zip("xyzw", ov[3:7]))},
                           ov[7:].reshape(3, 3), wmask.shape)
    omask = np.load(P.DEBUG / "look_overview_mask0.npy")
    wt, wxf, wiou = P.vision.fit_tilt([(wcam, wmask)], P.calib.carton_pose, P.calib.TILT_RANGE,
                                      occluders=P.calib.tray_walls())
    if wiou >= WRIST_IOU:
        return {"carton": P.se3(wxf), "tilt_deg": round(wt, 2), "score": float(score), "iou": float(wiou), "used_wrist": True}
    tilt, xf, iou = P.vision.fit_tilt([(ocam, omask), (wcam, wmask)], P.calib.carton_pose, P.calib.TILT_RANGE,
                                      occluders=P.calib.tray_walls())
    if abs(tilt - float(coarse_tilt)) > MAX_DISAGREE_DEG:
        # Real run 2026-11-25 (20261125_131254_run): at a steep carton the wrist prompt fell into the empty pocket,
        # the fit said 13.75 deg against the overview's 33.5, and the next line asked 0.79 rad/s. The task needs
        # the tilt to 5 deg; a wrist view that disagrees by more is the one that is wrong more often.
        print(f"refine: wrist+overview {tilt:.1f} deg vs overview {coarse_tilt:.1f}; keeping the overview", flush=True)
        return {"carton": coarse, "tilt_deg": float(coarse_tilt), "score": float(score), "iou": float(iou),
                "used_wrist": False}
    return {"carton": P.se3(xf), "tilt_deg": round(tilt, 2), "score": float(score), "iou": float(iou), "used_wrist": True}
