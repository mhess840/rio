"""Hand poses that put the held carton on the bay's goal: over it, in it, and back out.

Unprivileged: the carton's place in the hand is the grasp the graph planned (plan_grasp.GRASP), not a
measurement. hand = goal * held^-1; the descent runs along the crate's normal."""
import json
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_grasp import GRASP, GRASP_NOTE  # noqa: E402
from poses import se3, to_rt, vec  # noqa: E402


class Output(TypedDict):
    over: dict
    inserted: dict
    retreat: dict


def run(ctx: NodeContext, slot: dict, over_m: float = 0.18, sink_m: float = 0.004, retreat_m: float = 0.085) -> Output:
    del ctx
    gp, gr = to_rt(slot["goal"])
    n = vec(slot["normal"])
    # held = carton in the hand = GRASP^-1 (GRASP is the hand in the carton's frame)
    g_p, g_r = np.array(GRASP[0]), R.from_quat(GRASP[1])
    if GRASP_NOTE.exists():  # plan_grasp pinched higher up a steep carton: the carton sits that much lower in the hand
        g_p = g_p + [0.0, 0.0, float(json.loads(GRASP_NOTE.read_text())["raise_m"])]
    rel_r = g_r.inv()
    rel_p = -rel_r.apply(g_p)
    tr = gr * rel_r.inv()
    tp = gp - tr.apply(rel_p)
    return {"over": se3(tp + over_m * n, tr), "inserted": se3(tp - sink_m * n, tr), "retreat": se3(tp + retreat_m * n, tr)}
