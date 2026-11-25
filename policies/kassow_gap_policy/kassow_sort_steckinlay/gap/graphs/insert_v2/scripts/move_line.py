"""Move the TCP along a straight line to a pose, keeping the hand's full orientation.

Solves the line itself (kin.py: the arm's own kinematics, seeded waypoint to
waypoint from the measured joints) and streams it as a joint trajectory, one
waypoint per control step. The arm's own servo would drop or stall on the roll
about the tool axis, which the edge pinch needs.
"""
import os
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kin import kassow  # noqa: E402
from poses import to_rt  # noqa: E402


class Output(TypedDict):
    reached: bool
    position_error_mm: float
    rotation_error_deg: float
    waypoints: int


def run(ctx: NodeContext, target: dict, speed_mps: float = 0.10, turn_dps: float = 30.0,
        control_hz: float = 50.0, tolerance_mm: float = 3.0) -> Output:
    arm = kassow()
    fk = ctx.tool("robot.forward_kinematics", joint_configs=[])
    q0 = np.asarray(fk["joint_config"], float)
    p0, r0 = arm.tcp(q0)
    p_rt, _ = to_rt(ctx.tool("robot.get_ee_pose")["pose"])
    if np.linalg.norm(p_rt - p0) > float(os.environ.get("KASSOW_TCP_CHECK_M", "0.002")):  # our kinematics must agree with the runtime's
        raise RuntimeError(f"kin.py disagrees with the runtime's TCP by {1000 * np.linalg.norm(p_rt - p0):.1f} mm")
    p1, r1 = to_rt(target)
    turn = np.degrees(np.linalg.norm((r1 * r0.inv()).as_rotvec()))
    seconds = max(np.linalg.norm(p1 - p0) / speed_mps, turn / turn_dps, 0.2)
    n = int(np.ceil(seconds * control_hz))
    u = np.linspace(0, 1, n + 1)[1:]
    u = u * u * (3 - 2 * u)  # ease in and out
    rots = Slerp([0, 1], r0.__class__.concatenate([r0, r1]))(u)
    q, path, worst = q0, [], 0.0
    for k, s in enumerate(u):
        q, pe, re = arm.ik(p0 + s * (p1 - p0), rots[k], q)
        worst = max(worst, pe)
        path.append({"positions": q.tolist()})
    if worst > 0.002:
        raise RuntimeError(f"no IK along the line: {1000 * worst:.1f} mm off at worst")
    ctx.tool("robot.execute_trajectory", trajectory={"waypoints": path})
    q_end = np.asarray(ctx.tool("robot.forward_kinematics", joint_configs=[])["joint_config"], float)
    pe_, re_ = arm.tcp(q_end)
    pos_err = 1000 * float(np.linalg.norm(pe_ - p1))
    rot_err = float(np.degrees(np.linalg.norm((r1 * re_.inv()).as_rotvec())))
    return {"reached": pos_err <= tolerance_mm, "position_error_mm": round(pos_err, 1),
            "rotation_error_deg": round(rot_err, 1), "waypoints": len(path)}
