"""Hand poses that put the held carton on the bay's goal: over it, in it, and back out.

The carton's place in the hand is measured now, after the pull (the grasp never
lands exactly where it was aimed), and carried to the goal: hand = goal * held^-1.
The descent runs along the crate's normal, like the demonstration's.
"""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poses import se3, to_rt, vec  # noqa: E402


class Output(TypedDict):
    over: dict
    inserted: dict
    retreat: dict
    held_offset_mm: list


def run(ctx: NodeContext, hand: dict, carton: dict, slot: dict,
        over_m: float = 0.18, sink_m: float = 0.0, retreat_m: float = 0.085) -> Output:
    del ctx
    hp, hr = to_rt(hand)
    cp, cr = to_rt(carton)
    rel_p, rel_r = hr.inv().apply(cp - hp), hr.inv() * cr  # carton in the hand
    gp, gr = to_rt(slot["goal"])
    n = vec(slot["normal"])
    tr = gr * rel_r.inv()
    tp = gp - tr.apply(rel_p)
    return {
        "over": se3(tp + over_m * n, tr),
        "inserted": se3(tp - sink_m * n, tr),
        "retreat": se3(tp + retreat_m * n, tr),
        "held_offset_mm": [round(1000 * v, 1) for v in rel_p],
    }
