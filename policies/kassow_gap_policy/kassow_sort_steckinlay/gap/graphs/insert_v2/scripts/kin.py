"""Kassow KR1018 kinematics for graph scripts: forward kinematics and a damped least-squares IK.

Pure kinematics from the arm's own MJCF and its measured mount -- no simulator
state -- so the same code runs against the real arm. The TCP is the AG95's,
0.242 m out along the flange's z (0.19 AG95 + 0.022 spacer + 0.030 longer real fingers).
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

# The twin folder: $KASSOW_TWIN (the runners set it), else four levels above this file (gap/graphs/<graph>/scripts).
TWIN = Path(os.environ.get("KASSOW_TWIN", str(Path(__file__).resolve().parents[4])))
TCP_OFFSET = np.array([0.0, 0.0, float(os.environ.get("KASSOW_TCP_M", "0.242"))])  # AG95 TCP 0.19 + 0.022 spacer (17 mm standoffs + 5 mm camera bracket) + 0.030 longer real fingers (measured 2026-11-25)


class Kassow:
    def __init__(self) -> None:
        scene = json.loads((TWIN / "assets" / "scene.json").read_text())
        mount = scene["robot"]["base_pose_work_surface"]
        self.model = mj.MjModel.from_xml_path(str(TWIN / "assets" / "kr1018.xml"))
        self.data = mj.MjData(self.model)
        self.flange = self.model.body("end_effector").id
        self.base_r = R.from_quat(mount[3:])
        self.base_p = np.array(mount[:3]) + [0, 0, scene["table"]["height_above_floor_m"]]
        self.lo = self.model.jnt_range[:7, 0].copy()
        self.hi = self.model.jnt_range[:7, 1].copy()

    def tcp(self, q):
        """World TCP pose (position, Rotation) for 7 joint angles."""
        self.data.qpos[:7] = q
        mj.mj_kinematics(self.model, self.data)
        r = self.base_r * R.from_matrix(self.data.xmat[self.flange].reshape(3, 3))
        p = self.base_p + self.base_r.apply(self.data.xpos[self.flange]) + r.apply(TCP_OFFSET)
        return p, r

    def ik(self, p_goal, r_goal, seed, iters=60, tol=1e-5):
        """TCP pose -> joint angles, seeded (keep the seed close: it picks the arm's configuration)."""
        q = np.array(seed, float)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        err = np.inf
        for _ in range(iters):
            p, r = self.tcp(q)
            e_p = p_goal - p
            e_r = (r_goal * r.inv()).as_rotvec()
            err = np.linalg.norm(np.r_[e_p, 0.1 * e_r])
            if err < tol:
                break
            mj.mj_comPos(self.model, self.data)
            point = self.data.xpos[self.flange] + self.data.xmat[self.flange].reshape(3, 3) @ TCP_OFFSET
            mj.mj_jac(self.model, self.data, jp, jr, point, self.flange)
            # the Jacobian is in the base frame; the errors are in the world frame
            e = np.r_[self.base_r.inv().apply(e_p), self.base_r.inv().apply(e_r)]
            jac = np.vstack((jp, jr))[:, :7]
            q = np.clip(q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e), self.lo, self.hi)
        p, r = self.tcp(q)
        return q, float(np.linalg.norm(p_goal - p)), float(np.linalg.norm((r_goal * r.inv()).as_rotvec()))


@lru_cache(maxsize=1)
def kassow() -> Kassow:
    return Kassow()
