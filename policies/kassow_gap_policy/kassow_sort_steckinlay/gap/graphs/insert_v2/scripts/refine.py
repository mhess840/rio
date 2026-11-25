"""The carton's pose from two views: the overview mask taken by look.py, and the wrist camera now, at the pregrasp."""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perception as P  # noqa: E402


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
    tilt, xf, iou = P.vision.fit_tilt([(ocam, omask), (wcam, wmask)], P.calib.carton_pose, P.calib.TILT_RANGE,
                                      occluders=P.calib.tray_walls())
    return {"carton": P.se3(xf), "tilt_deg": round(tilt, 2), "score": float(score), "iou": float(iou), "used_wrist": True}
