"""Where the carton is, from the overview camera alone: SAM 3.1 at the tray's carton place, then the tilt whose
resting pose (rim + floor + foam stopper) best matches the mask. refine.py repeats it with the wrist view added."""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perception as P  # noqa: E402


class Output(TypedDict):
    carton: dict
    tilt_deg: float
    score: float
    iou: float


def run(ctx: NodeContext) -> Output:
    try:
        return _run(ctx)
    except Exception:
        import traceback; traceback.print_exc()
        raise


def _run(ctx: NodeContext) -> Output:
    rgb, cam = P.camera(ctx, "overview")
    prior = P.calib.carton_prior()
    mask, score = P.carton_mask(rgb, cam, prior, name="look_overview")
    P.save("look_overview", rgb, [mask])
    P.np.save(P.DEBUG / "overview_pose.npy", P.np.r_[cam.t, cam.r.as_quat(), cam.K.ravel()])
    # How the carton can rest (rim + floor + foam stopper) leaves one unknown, its tilt: fit that, not 6 DoF,
    # which one view cannot pin along its ray (run/probe_tiltfit.log: 7-12 mm / 8 deg off vs < 2 mm / 1.3 deg).
    tilt, xf, iou = P.vision.fit_tilt([(cam, mask)], P.calib.carton_pose, P.calib.TILT_RANGE, occluders=P.calib.tray_walls())
    return {"carton": P.se3(xf), "tilt_deg": round(tilt, 2), "score": float(score), "iou": float(iou)}
