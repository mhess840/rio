"""Bay 1's goal from the jev camera: each wall's offset and turn fitted to its top edge in the image, then the
carton's goal centred between them (twin.slot_goal's construction, on measured walls)."""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perception as P  # noqa: E402


class Output(TypedDict):
    goal: dict
    normal: dict
    walls: list


def run(ctx: NodeContext, space: int = 1) -> Output:
    np, V, C = P.np, P.vision, P.calib
    rgb, cam = P.camera(ctx, "jev")
    walls, masks, report = [], [], []
    for strip in (space - 1, space):
        # The wing's top edge: a thin cut-cardboard line over the dark faces, fitted in offset and turn
        # (vision.measure_wall_edge). SAM at a point of the wing returned its face or the bay beside it depending on
        # the bend, and both masks share the top edge only as one of two boundaries (run/probe_perception_v3*.log).
        p, contrast = V.measure_wall_edge(rgb, cam, C.CRATE_P, C.CRATE_R, strip)
        if contrast < 15:
            raise RuntimeError(f"no clear top edge of the strip-{strip} wall (contrast {contrast:.0f})")
        walls.append(V.wall_pose(C.CRATE_P, C.CRATE_R, strip, *p))
        report.append({"strip": strip, "offset_mm": round(1000 * p[0], 1), "turn_deg": round(float(np.degrees(p[1])), 2),
                       "edge_contrast": round(contrast, 1)})
    P.save("look_bay_jev", rgb, [])
    gp, gr = V.slot_goal(walls, C.CRATE_P, C.CRATE_R)
    n = C.CRATE_NORMAL
    return {"goal": P.se3(np.r_[gp, gr.as_quat()]), "normal": {"x": n[0], "y": n[1], "z": n[2]}, "walls": report}
