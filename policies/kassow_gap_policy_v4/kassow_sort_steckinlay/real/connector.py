"""The six ``robot.*`` tools the insert_v2 graph calls, on a :class:`backend.KassowBackend`.

Tools: robot.forward_kinematics, robot.get_ee_pose, robot.execute_trajectory, robot.set_grip,
robot.get_gripper, robot.get_observation. Same inputs and outputs as in the simulation, so the graph runs
unchanged. Kinematics, TCP (kin.TCP_OFFSET: 0.242 m along the flange z: AG95 + 22 mm spacer + 30 mm longer real fingers) and the robot's mount come from the twin
(``gap/graphs/insert_v2/scripts/kin.py``, ``assets/scene.json``), cameras from ``assets/scene.json``.

Safety, before any motion reaches the backend:
* the first waypoint must be within ``start_tol_rad`` of the measured joints,
* every waypoint inside the joint limits; a path that would turn a joint faster than ``max_joint_speed``
  (rad/s) is played slower,
* the TCP never below ``min_tcp_z`` above the table top (work-surface z),
* ``speed_scale`` < 1 stretches every trajectory in time (same path, slower),
* ``confirm``: each motion waits for Enter on the terminal; ``dry_run``: nothing moves, the joints are
  advanced virtually (the cameras still show the real scene).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
sys.path.insert(0, str(TWIN / "gap" / "graphs" / "insert_v2" / "scripts"))
from kin import TCP_OFFSET, kassow  # noqa: E402
from poses import se3  # noqa: E402

from backend import AG95_STROKE_M, CAMERAS, KassowBackend  # noqa: E402

# Jaw opening for the graph's fraction_closed, measured on the AG95 model in assets/kr1018.xml
# (fraction 0 = open, 1 = shut). The graph uses 0.34 (open, 67 mm), 0.95 (close) and width 0.038 (release).
_FRACTION = np.array([0.0, 0.2, 0.34, 0.5, 0.8, 0.95, 1.0])
_WIDTH_M = np.array([0.0952, 0.0795, 0.0673, 0.0522, 0.0221, 0.0068, 0.0017])
CONTROL_HZ = 50.0


def width_for_fraction(fraction_closed: float) -> float:
    return float(np.interp(np.clip(fraction_closed, 0, 1), _FRACTION, _WIDTH_M))


class KassowRealConnector:
    def __init__(self, backend: KassowBackend, *, dry_run: bool = True, confirm: bool = True,
                 speed_scale: float = 0.5, max_joint_speed: float = 0.8, min_tcp_z: float = 0.02,
                 start_tol_rad: float = 0.05, log=print) -> None:
        from gap_core.tools import ToolRegistry

        self.backend, self.dry_run, self.confirm = backend, dry_run, confirm
        self.speed_scale, self.max_joint_speed = float(speed_scale), float(max_joint_speed)
        self.min_tcp_z, self.start_tol = float(min_tcp_z), float(start_tol_rad)
        self.log = log
        self.arm = kassow()
        scene = json.loads((TWIN / "assets" / "scene.json").read_text())
        self.table_z = float(scene["table"]["height_above_floor_m"])  # world z of the table top
        self.cams = scene["cameras"]
        self._virtual_q = None if not dry_run else np.asarray(backend.joints(), float)
        self._virtual_width = None
        self.tool_registry = ToolRegistry()
        for name, fn, summary in [
            ("robot.forward_kinematics", self.forward_kinematics, "Current joints, and TCP poses of joint vectors."),
            ("robot.get_ee_pose", self.get_ee_pose, "The TCP pose now (world frame)."),
            ("robot.execute_trajectory", self.execute_trajectory, "Follow a dense joint trajectory (50 Hz)."),
            ("robot.set_grip", self.set_grip, "Drive the AG95 jaws (fraction_closed or width_m)."),
            ("robot.get_gripper", self.get_gripper, "Jaw opening as a fraction of the stroke (1 open)."),
            ("robot.get_observation", self.get_observation, "RGB frames of overview, jev and wrist with poses."),
        ]:
            self.tool_registry.register_callable(name, fn, summary=summary, requires_ctx=False)

    # ---------------------------------------------------------------- state
    def _q(self) -> np.ndarray:
        return self._virtual_q.copy() if self.dry_run else np.asarray(self.backend.joints(), float)

    def forward_kinematics(self, joint_configs=None, **_):
        q = self._q()
        poses = [se3(*self.arm.tcp(np.asarray(c, float))) for c in (joint_configs or [])]
        return {"joint_config": q.tolist(), "poses": poses}

    def get_ee_pose(self, **_):
        return {"pose": se3(*self.arm.tcp(self._q()))}

    # ---------------------------------------------------------------- motion
    def execute_trajectory(self, trajectory=None, **_):
        pts = [w["positions"] if isinstance(w, dict) else w for w in (trajectory or {}).get("waypoints", [])]
        if not pts:
            raise ValueError("robot.execute_trajectory: no waypoints")
        path = np.asarray(pts, float)[:, :7]
        q0 = self._q()
        if np.max(np.abs(path[0] - q0)) > self.start_tol + self.max_joint_speed / CONTROL_HZ:
            raise RuntimeError(f"trajectory starts {np.degrees(np.max(np.abs(path[0] - q0))):.1f} deg away from the arm")
        lo, hi = self.arm.lo, self.arm.hi
        if np.any(path < lo - 1e-6) or np.any(path > hi + 1e-6):
            raise RuntimeError("trajectory leaves the joint limits")
        hz = CONTROL_HZ * self.speed_scale
        speed = float(np.max(np.abs(np.diff(np.vstack([q0, path]), axis=0)))) * hz
        if speed > self.max_joint_speed:  # same path, played slower so no joint exceeds the limit
            self.log(f"[move] {speed:.2f} rad/s over the limit {self.max_joint_speed}: slowed down x{self.max_joint_speed / speed:.2f}")
            hz *= self.max_joint_speed / speed
        tcp_z = min(self.arm.tcp(q)[0][2] for q in path[:: max(1, len(path) // 50)]) - self.table_z
        tcp_z = min(tcp_z, self.arm.tcp(path[-1])[0][2] - self.table_z)
        if tcp_z < self.min_tcp_z:
            raise RuntimeError(f"TCP would go {1000 * tcp_z:.0f} mm above the table, below the floor of {1000 * self.min_tcp_z:.0f} mm")
        end = self.arm.tcp(path[-1])[0]
        self.log(f"[move] {len(path)} waypoints, {len(path) / hz:.1f} s, to TCP "
                 f"({end[0]:.3f}, {end[1]:.3f}, {end[2] - self.table_z:.3f}) m above table, lowest TCP {1000 * tcp_z:.0f} mm")
        if self.confirm:
            input("        Enter = fahren, Ctrl-C = abbrechen ")
        if self.dry_run:
            self._virtual_q = path[-1].copy()
        else:
            try:
                self.backend.stream_joints(path, hz)
            except BaseException:
                self.backend.stop()
                raise
        err = float(np.max(np.abs(self._q() - path[-1])))
        return {"status": "ok", "final_tracking_error_rad": round(err, 4), "waypoints": len(path)}

    # ---------------------------------------------------------------- gripper
    def set_grip(self, fraction_closed: float = -1.0, width_m: float = -1.0, ramp_steps: int = 24,
                 settle_steps: int = 0, **_):
        width = float(width_m) if width_m >= 0 else width_for_fraction(fraction_closed)
        width = float(np.clip(width, 0.0, AG95_STROKE_M))
        seconds = max((ramp_steps + settle_steps) / CONTROL_HZ, 0.3)
        self.log(f"[grip] jaws to {1000 * width:.0f} mm over {seconds:.1f} s")
        if self.dry_run:
            self._virtual_width = width
        else:
            self.backend.gripper_move(width, seconds)
        return {"status": "ok", "width_m": width}

    def get_gripper(self, **_):
        w = self._virtual_width if self.dry_run and self._virtual_width is not None else self.backend.gripper_width()
        if self.dry_run and self._virtual_width is not None and self._virtual_width < 0.024:
            w = 0.0245  # dry run: pretend the 24 mm carton is between the jaws
        return {"position": float(w) / AG95_STROKE_M, "width_m": float(w)}

    # ---------------------------------------------------------------- cameras
    def _camera_pose(self, name: str):
        c = self.cams[name]
        if name == "wrist":  # on the flange: flange pose (from the measured joints) * hand-eye pose_tcp
            q = np.asarray(self.backend.joints(), float)
            p_tcp, r = self.arm.tcp(q)
            p_flange = p_tcp - r.apply(TCP_OFFSET)
            x = np.asarray(c["pose_tcp"], float)
            return p_flange + r.apply(x[:3]), r * R.from_quat(x[3:7])
        x = np.asarray(c["pose_work_surface"], float)
        return x[:3] + [0.0, 0.0, self.table_z], R.from_quat(x[3:7])

    def get_observation(self, **_):
        frames = []
        for name in CAMERAS:
            c = self.cams[name]
            rgb = np.asarray(self.backend.image(name))[..., :3].astype(np.uint8)
            p, r = self._camera_pose(name)
            K = [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]]
            frames.append({"name": name, "rgb": rgb, "pose": se3(p, r), "intrinsics": K})
        return {"cameras": frames, "time": time.time()}
