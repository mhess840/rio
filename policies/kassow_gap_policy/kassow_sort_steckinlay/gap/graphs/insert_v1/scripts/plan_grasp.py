"""Grasp poses from where the carton is, by the demonstration's hand-in-carton transforms.

The demonstrated pinch is on the carton's upper edge, 58 mm out along its long
axis; the approach comes from 120 mm out and slightly to the side. The carton is
pulled out of the foam pocket along its own long axis, as the demonstration does.
"""
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poses import se3, to_rt  # noqa: E402

# TCP in the carton's frame, measured on the reference (run/keyposes.json): position [m], quat xyzw.
PREGRASP = ([-0.0197, -0.0282, 0.1196], [-0.0089, -0.9997, 0.0028, -0.0235])
GRASP = ([0.0005, 0.0027, 0.0583], [0.0035, -0.9997, -0.0028, -0.0245])


class Output(TypedDict):
    pregrasp: dict
    above: dict
    grasp: dict
    pulled: dict
    clear: dict


def run(ctx: NodeContext, carton: dict, pull_m: float = 0.072, clear_z: float = 1.30, above_m: float = 0.06) -> Output:
    del ctx
    cp, cr = to_rt(carton)

    def hand(rel):
        p, q = rel
        return cp + cr.apply(p), cr * R.from_quat(q)

    gp, gr = hand(GRASP)
    pp, pr = hand(PREGRASP)
    axis = cr.apply([0, 0, 1])
    above = gp + above_m * axis  # straight down the carton's long axis onto its edge
    out_p = gp + pull_m * axis  # out of the pocket along the carton's long axis
    clear_p = np.array([out_p[0], out_p[1], max(clear_z, out_p[2])])
    return {"pregrasp": se3(pp, pr), "above": se3(above, gr), "grasp": se3(gp, gr), "pulled": se3(out_p, gr), "clear": se3(clear_p, gr)}
