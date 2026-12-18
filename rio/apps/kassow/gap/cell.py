# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``robot.*`` tools of the GaP package's graphs, on the real Kassow cell.

The package's ``insert_v2`` graph calls six tools (RoboSimStudio names):

=============================  ==============================================================
``robot.get_observation``      RGB, pose and intrinsics of the jev, overview and wrist cameras
``robot.forward_kinematics``   with ``joint_configs=[]``: the measured joints
``robot.get_ee_pose``          the twin TCP (``Frames.tcp_offset_m``) in the twin's world frame
``robot.execute_trajectory``   a dense joint path (50 Hz waypoints), streamed with the
                               joint velocity servo after a safety check and operator approval
``robot.set_grip``             gripper opening from ``fraction_closed`` or ``width_m``
``robot.get_gripper``          measured gripper opening, ``position`` 1 open, 0 shut
=============================  ==============================================================

Poses are in the twin's world (``twin.Frames``). Camera poses come from the
packaged rio calibrations (``rio/apps/kassow/calibration``), not from the package.
"""

from __future__ import annotations

import itertools
import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation

from rio.apps.kassow import gripper as mounted
from rio.apps.kassow.camera_calibration import CameraCalibration

from .twin import TCP_OFFSET_M, Frames, from_se3, se3
from .workflow import Stopped

CONTROL_DT_S = 0.02
"""Waypoint spacing of ``move_line.py`` (``control_hz=50``)."""
TICK_S = 0.01
"""Servo tick (100 Hz, the arm's command rate)."""
MAX_JOINT_SPEED = 0.6
"""Feed-forward ceiling of the servo and the fastest waypoint step a path may ask for, rad/s."""
MAX_TRACKING_RAD = 0.08
"""Stop when a joint lags its target by more than this."""
SETTLE_RAD = 0.004
"""A path has ended when every joint is this close to its last waypoint."""
SETTLE_TIMEOUT_S = 4.0
MAX_START_GAP_RAD = 0.03
"""A path must start this close to the measured joints."""
MAX_TRAVEL_RAD = np.radians([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 135.0])
"""Per-joint limit of one path (the same as ``skills.TARGET_MAX_TRAVEL_RAD`` on ``graph-handeye``)."""
CAMERA_CLEARANCE_M = 0.28
"""Arm centre line to the jev camera (2026-11-16: the arm touched it at 190 mm)."""
FLOOR_CLEARANCE_M = 0.03
"""The TCP stays this far above the work surface."""
CARTON_THICKNESS_M = 0.024
"""What a dry run pretends the closed jaws stopped on."""
GRIPPER_SETTLE_S = 1.5
"""Gripper feedback arrives at about 2 Hz; wait for a fresh reading."""
MAX_MODEL_OFFSET_M = 0.010
MAX_MODEL_OFFSET_DEG = 3.0
"""Largest gap between the package's arm model and the controller's TCP that the correction may take up.
Measured 2026-11-24 at the demo start: 4.0 mm and 0.85 deg."""


def corrected_kin_class(base: Any) -> Any:
    """``scripts/kin.py``'s ``Kassow`` with its TCP moved onto the controller's.

    The package's model (identical to rio's URDF) and the Kassow controller disagree by a few
    millimetres. ``move_line.py`` plans from ``kin.tcp`` and refuses a line when that is more than
    2 mm from ``robot.get_ee_pose``. :meth:`CellTools.forward_kinematics` measures the gap at the
    start of every line and stores it here, so the line, and the IK along it, are in the
    controller's frame and the real TCP runs straight onto the target.
    """

    class CorrectedKassow(base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.offset_p = np.zeros(3)
            self.offset_r = Rotation.identity()

        def model_tcp(self, q):
            """The package model's TCP, uncorrected."""
            return base.tcp(self, q)

        def tcp(self, q):
            p, r = base.tcp(self, q)
            return p + self.offset_p, Rotation.from_matrix(self.offset_r.as_matrix() @ r.as_matrix())

    CorrectedKassow.__name__ = CorrectedKassow.__qualname__ = base.__name__
    return CorrectedKassow


FINGER_CLEARANCE_M = 0.015
"""A path is refused when a finger comes closer than this to a tray wall in the model (run 2: a finger caught
the tray's rim during the reach, 2026-11-24)."""


def FINGER_POINTS(opening: float) -> np.ndarray:
    """Points on both fingers in the TCP frame (jaws along y, approach along z) for ``opening`` (0..1).

    Inner pad faces at +-half the measured jaw distance of the mounted AG-105 (whatever gripper the package
    models), the finger body 12 mm behind them; along x the pad width
    (21 mm); along z from 20 mm behind the TCP to the fingertip, 17 mm beyond it (pad depth 34 mm).
    """
    half = 0.5 * mounted.width_m(opening)
    return np.array(
        [
            [x, s * (half + d), z]
            for s in (-1.0, 1.0)
            for d in (0.0, 0.012)
            for x in (-0.0105, 0.0105)
            for z in (-0.02, 0.0, 0.017)
        ]
    )


class Arm(Protocol):
    """The arm and gripper under the tools."""

    def joints(self) -> np.ndarray: ...
    def world_flange(self) -> np.ndarray: ...
    def follow(self, path: np.ndarray, dt: float, should_stop: Callable[[], bool]) -> None: ...
    def opening(self) -> float: ...
    def set_opening(self, opening: float, wait_s: float) -> None: ...


Photo = Callable[[str], np.ndarray | None]
"""``photo(role)``: a fresh RGB frame of ``wrist``, ``overview`` or ``jev``; None when that camera is off."""


@dataclass
class Guard:
    """Checks a joint path before it runs.

    Attributes:
        kin: The package's kinematics (``scripts/kin.py``): link positions, joint limits.
        keep_out: World points the arm's centre line keeps away from, with their radius.
        floor_z: Lowest world z of the TCP.
    """

    kin: Any
    keep_out: list[tuple[np.ndarray, float]]
    floor_z: float
    max_travel: np.ndarray = field(default_factory=lambda: MAX_TRAVEL_RAD.copy())
    obstacles: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    """Axis-aligned boxes (world centre, half extents) the fingers keep ``FINGER_CLEARANCE_M`` from: the tray walls."""

    def problems(self, path: np.ndarray, q_now: np.ndarray, dt: float, opening: float | None = None) -> list[str]:
        """Every reason not to run ``path`` (rows of 7 joint angles, spaced ``dt``) from ``q_now``.

        ``opening`` (0..1) places the fingers for the obstacle check; None skips it.
        """
        out = []
        if path.ndim != 2 or path.shape[1] != 7 or not np.isfinite(path).all():
            return ["the path is not a finite N x 7 array"]
        gap = np.max(np.abs(path[0] - q_now))
        if gap > MAX_START_GAP_RAD:
            out.append(f"starts {np.degrees(gap):.1f} deg away from the measured joints")
        steps = np.abs(np.diff(np.vstack([q_now, path]), axis=0))
        fastest = float(np.max(steps)) / dt
        if fastest > MAX_JOINT_SPEED:
            out.append(f"asks for {fastest:.2f} rad/s (limit {MAX_JOINT_SPEED})")
        lo, hi = self.kin.lo, self.kin.hi
        if (path < lo - 1e-6).any() or (path > hi + 1e-6).any():
            out.append("leaves the joint limits")
        every = np.vstack([q_now, path])
        span = every.max(axis=0) - every.min(axis=0)
        over = np.flatnonzero(span > self.max_travel)
        if over.size:
            out.append(f"joints {[int(j) + 1 for j in over]} travel more than allowed ({np.degrees(span).round(0)} deg)")
        worst_clear, worst_z = np.inf, np.inf
        for q in [*path[:: max(1, len(path) // 40)], path[-1]]:
            points = self.chain(np.asarray(q))
            worst_z = min(worst_z, float(points[-1][2]))
            for centre, radius in self.keep_out:
                clear = _distance_to_polyline(centre, points)
                worst_clear = min(worst_clear, clear - radius)
        if worst_clear < 0:
            out.append(f"passes {-1000 * worst_clear:.0f} mm inside a camera keep-out")
        if worst_z < self.floor_z:
            out.append(f"TCP goes down to z={worst_z:.3f} m (floor {self.floor_z:.3f})")
        if opening is not None and self.obstacles:
            clear = min(self.finger_clearance(q, opening) for q in [*path[:: max(1, len(path) // 40)], path[-1]])
            if clear < FINGER_CLEARANCE_M:
                out.append(f"a finger comes {1000 * clear:.0f} mm from a tray wall (limit {1000 * FINGER_CLEARANCE_M:.0f})")
        return out

    def finger_clearance(self, q: np.ndarray, opening: float) -> float:
        """Smallest distance from the fingers at ``q`` to an obstacle box (0 inside one)."""
        p, r = self.kin.tcp(q)
        rot = r.as_matrix()
        points = p + FINGER_POINTS(opening) @ rot.T
        best = np.inf
        for centre, half in self.obstacles:
            gap = np.maximum(np.abs(points - centre) - half, 0.0)
            best = min(best, float(np.min(np.linalg.norm(gap, axis=1))))
        return best

    def chain(self, q: np.ndarray) -> np.ndarray:
        """World positions of the arm's body origins from base to flange, then the TCP."""
        p_tcp, _ = self.kin.tcp(q)  # runs mj_kinematics for q
        bodies = self.kin.data.xpos[1 : self.kin.flange + 1]
        world = self.kin.base_p + self.kin.base_r.apply(bodies)
        return np.vstack([world, p_tcp])


def _distance_to_polyline(point: np.ndarray, line: np.ndarray) -> float:
    best = np.inf
    for a, b in itertools.pairwise(line):
        ab = b - a
        t = 0.0 if not ab.any() else float(np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(point - (a + t * ab))))
    return best


class Operator:
    """The person at the cell, answering on stdin: Enter or ``y`` runs a motion, ``q`` stops.

    Lines are read on a thread, so a ``q`` typed during a motion stops it at the next servo tick.
    Run under ``tail -f keys | ...`` to answer from another shell by appending lines.

    Args:
        auto: Approve every motion without asking (dry runs).
    """

    def __init__(self, auto: bool = False) -> None:
        self.auto = auto
        self._lines: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            word = line.strip().lower()
            if word in ("q", "quit", "stop", "n", "no"):
                self._stop.set()
            self._lines.put(word)

    def stopped(self) -> bool:
        """True once the operator has typed ``q``."""
        return self._stop.is_set()

    def confirm(self, text: str) -> bool:
        """Show ``text`` and wait for Enter/``y`` (True) or ``q``/``n`` (False)."""
        print(f"\n>>> {text}\n>>> Enter or y = run, q = stop", flush=True)
        if self.auto:
            print(">>> (dry run: approved)", flush=True)
            return not self.stopped()
        while True:
            word = self._lines.get()
            if word in ("", "y", "yes", "go", "weiter"):
                return not self.stopped()
            if word in ("q", "quit", "stop", "n", "no"):
                return False


class CellTools:
    """The ``robot.*`` tools on one arm, one set of cameras and one operator.

    Args:
        arm: Live or dry arm.
        photo: Fresh RGB frame per camera role.
        calibrations: Camera calibration per role (``wrist``, ``overview``, ``jev``).
        frames: Twin world and Kassow base.
        guard: Path checks.
        operator: Approves each motion.
        speed_scale: Plays every path this much slower than planned (0.5: half speed).
        frames_dir: Every observation's raw images are saved here as ``<n>_<camera>.png``; None saves nothing.
    """

    def __init__(
        self,
        arm: Arm,
        photo: Photo,
        calibrations: dict[str, CameraCalibration],
        frames: Frames,
        guard: Guard,
        operator: Operator,
        speed_scale: float = 1.0,
        frames_dir: Path | None = None,
    ) -> None:
        if not 0.0 < speed_scale <= 1.0:
            raise ValueError("speed_scale must be in (0, 1]")
        self.speed_scale = speed_scale
        self.frames_dir = frames_dir
        self._observations = 0
        self.opening_cmd: float | None = None
        """Last commanded gripper opening; the finger check uses it."""
        self.arm = arm
        self.photo = photo
        self.calibrations = calibrations
        self.frames = frames
        self.guard = guard
        self.operator = operator
        self.tools: dict[str, Callable[..., dict[str, Any]]] = {
            "robot.get_observation": self.get_observation,
            "robot.forward_kinematics": self.forward_kinematics,
            "robot.get_ee_pose": self.get_ee_pose,
            "robot.execute_trajectory": self.execute_trajectory,
            "robot.set_grip": self.set_grip,
            "robot.get_gripper": self.get_gripper,
        }

    def __call__(self, name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if name not in self.tools:
            raise KeyError(f"the real cell has no tool {name!r}")
        return self.tools[name](**inputs)

    # --- reading --------------------------------------------------------------

    def get_observation(self) -> dict[str, Any]:
        """Every camera now: ``{"cameras": [{name, rgb, pose, intrinsics}], "joint_config": q}`` in the twin's world.

        ``joint_config`` holds the arm's 7 measured joints at the frames (the arm stands still while they are taken),
        so the wrist frame can be tied to the exact arm pose.
        """
        cameras = []
        for role, cal in self.calibrations.items():
            rgb = self.photo(role)
            if rgb is None:
                continue
            if cal.is_wrist:
                assert cal.tcp_from_camera is not None
                pose = self.arm.world_flange() @ cal.tcp_from_camera
            else:
                assert cal.base_from_camera is not None
                pose = self.frames.to_world(cal.base_from_camera)
            cameras.append({"name": role, "rgb": rgb, "pose": se3(pose), "intrinsics": cal.camera_matrix.tolist()})
        observation = {"cameras": cameras, "joint_config": np.asarray(self.arm.joints(), dtype=float).round(5).tolist()}
        if self.frames_dir is not None:
            self._observations += 1
            save_frames(self.frames_dir, observation, prefix=f"{self._observations:02d}_")
        return observation

    def forward_kinematics(self, joint_configs: list | None = None) -> dict[str, Any]:
        """The measured joints (the graphs only call it with ``joint_configs=[]``); re-measures the model offset."""
        if joint_configs:
            raise NotImplementedError("forward_kinematics for given joints is not offered on the real cell")
        q = self.arm.joints()
        self.sync_model(q)
        return {"joint_config": q.tolist()}

    def sync_model(self, q: np.ndarray) -> None:
        """Store the gap between the package's arm model and the controller's TCP at ``q`` in the model.

        Raises:
            RuntimeError: The gap is larger than the correction may take up.
        """
        kin = self.guard.kin
        if not hasattr(kin, "model_tcp"):
            return
        flange = self.arm.world_flange()
        p_real = flange[:3, 3] + flange[:3, :3] @ [0.0, 0.0, self.frames.tcp_offset_m]
        p_model, r_model = kin.model_tcp(q)
        offset_p = p_real - p_model
        offset_r = Rotation.from_matrix(flange[:3, :3] @ r_model.as_matrix().T)
        mm, deg = 1000 * float(np.linalg.norm(offset_p)), float(np.degrees(offset_r.magnitude()))
        if mm > 1000 * MAX_MODEL_OFFSET_M or deg > MAX_MODEL_OFFSET_DEG:
            raise RuntimeError(f"arm model and controller disagree by {mm:.1f} mm / {deg:.2f} deg")
        kin.offset_p, kin.offset_r = offset_p, offset_r
        logger.info("model offset {:.1f} mm / {:.2f} deg", mm, deg)

    def get_ee_pose(self) -> dict[str, Any]:
        """The TCP (between the pads) in the world, through the real flange and adapter plate."""
        flange = self.arm.world_flange()
        tcp = flange.copy()
        tcp[:3, 3] = flange[:3, 3] + flange[:3, :3] @ [0.0, 0.0, self.frames.tcp_offset_m]
        return {"pose": se3(tcp)}

    def get_gripper(self) -> dict[str, Any]:
        """Measured gripper opening, 1 open and 0 shut (the twin's ``position``)."""
        return {"position": float(self.arm.opening())}

    # --- moving ---------------------------------------------------------------

    def execute_trajectory(self, trajectory: dict) -> dict[str, Any]:
        """Check, show, and on approval stream one joint path (waypoints ``CONTROL_DT_S`` apart).

        Raises:
            RuntimeError: The guard refused the path.
            Stopped: The operator declined or stopped it.
        """
        path = np.asarray([w["positions"] for w in trajectory["waypoints"]], dtype=float)
        q_now = self.arm.joints()
        dt = CONTROL_DT_S / self.speed_scale
        if self.opening_cmd is None:
            self.opening_cmd = float(self.arm.opening())
        problems = self.guard.problems(path, q_now, dt, opening=self.opening_cmd)
        if problems:
            raise RuntimeError("path refused: " + "; ".join(problems))
        start = self.guard.chain(q_now)[-1]
        end = self.guard.chain(path[-1])[-1]
        travel = np.degrees(np.max(np.abs(path - q_now), axis=0))
        text = (
            f"line {1000 * np.linalg.norm(end - start):.0f} mm in {len(path) * dt:.1f} s, "
            f"TCP {np.round(start, 3).tolist()} -> {np.round(end, 3).tolist()} (world), "
            f"largest joint change {travel.max():.1f} deg (J{int(travel.argmax()) + 1})"
        )
        if not self.operator.confirm(text):
            raise Stopped("operator declined the motion")
        self.arm.follow(path, dt, self.operator.stopped)
        return {}

    def set_grip(
        self,
        fraction_closed: float | None = None,
        width_m: float | None = None,
        ramp_steps: int = 0,
        settle_steps: int = 0,
    ) -> dict[str, Any]:
        """Drive the gripper. ``fraction_closed`` 0 is open, 1 shut; ``width_m`` is the jaw distance in the package's
        gripper model (``Frames.gripper``)."""
        if fraction_closed is not None and width_m is None:
            opening = 1.0 - float(fraction_closed)
        elif width_m is not None and fraction_closed is None:
            opening = self.frames.gripper.opening(float(width_m))
        else:
            raise ValueError("give exactly one of fraction_closed and width_m")
        opening = float(np.clip(opening, 0.0, 1.0))
        wait = max(GRIPPER_SETTLE_S, (ramp_steps + settle_steps) * CONTROL_DT_S)
        print(f"    gripper -> opening {opening:.2f} ({1000 * mounted.width_m(opening):.0f} mm)", flush=True)
        self.arm.set_opening(opening, wait)
        self.opening_cmd = opening
        return {"opening": opening}


# --- arms ---------------------------------------------------------------------


class DryArm:
    """A virtual arm on the package's kinematics: paths jump to their end, the gripper does as told.

    A closed gripper reports a held carton, so ``check_grip`` passes and the dry run goes on to the insert.
    """

    def __init__(self, kin: Any, q0: np.ndarray, opening: float = 0.66, tcp_offset_m: float = TCP_OFFSET_M) -> None:
        self.kin = kin
        self.tcp_offset_m = tcp_offset_m
        self.q = np.asarray(q0, dtype=float).copy()
        self.commanded = opening

    def joints(self) -> np.ndarray:
        return self.q.copy()

    def world_flange(self) -> np.ndarray:
        p, r = self.kin.tcp(self.q)
        out = np.eye(4)
        out[:3, :3] = r.as_matrix()
        out[:3, 3] = p - r.apply([0.0, 0.0, self.tcp_offset_m])
        return out

    def follow(self, path: np.ndarray, dt: float, should_stop: Callable[[], bool]) -> None:
        del dt, should_stop
        self.q = np.asarray(path[-1], dtype=float).copy()

    def opening(self) -> float:
        return max(self.commanded, mounted.opening_for_width(CARTON_THICKNESS_M)) if self.commanded < 0.2 else self.commanded

    def set_opening(self, opening: float, wait_s: float) -> None:
        del wait_s
        self.commanded = opening


class LiveArm:
    """The Kassow (``joint_vel`` controller) and the gripper of a started environment.

    Args:
        env: Started environment whose arm runs the ``joint_vel`` controller.
        frames: Twin world and Kassow base.
    """

    def __init__(self, env, frames: Frames) -> None:
        name = getattr(getattr(env.robot.arm, "robot_controller", None), "name", "")
        if name and name != "JOINT_VEL":
            raise RuntimeError(f"the arm runs {name}; paths need the joint_vel controller")
        self.env = env
        self.frames = frames

    def _state(self) -> dict:
        state = self.env.robot.arm.get_state()
        alarm = int(state.get("alarm_code", 0) or 0)
        if alarm:
            raise RuntimeError(f"KORD alarm 0x{alarm:08x}")
        return state

    def joints(self) -> np.ndarray:
        return np.asarray(self._state()["joint_q"], dtype=float)

    def world_flange(self) -> np.ndarray:
        return self.frames.world_from_flange(np.asarray(self._state()["eef_pose"], dtype=float))

    def follow(self, path: np.ndarray, dt: float, should_stop: Callable[[], bool]) -> None:
        """Stream ``path`` through the joint velocity servo and wait until the arm stands on its end."""
        from rio_hw import time

        from rio.policies.rollout.joint_servo import JointVelocityServo

        arm = self.env.robot.arm
        servo = JointVelocityServo(MAX_JOINT_SPEED)
        q_start = self.joints()
        path = np.vstack([q_start, path])
        last = len(path) - 1
        t0 = time.now()
        try:
            while True:
                now = time.now()
                k = (now - t0) / dt
                i = min(int(k), last)
                target = path[i] if i == last else path[i] + (k - i) * (path[i + 1] - path[i])
                q = self.joints()
                lag = float(np.max(np.abs(target - q)))
                if lag > MAX_TRACKING_RAD:
                    raise RuntimeError(f"the arm lags {np.degrees(lag):.1f} deg behind the path")
                if should_stop():
                    raise Stopped("operator stopped the motion")
                if k >= last:
                    if float(np.max(np.abs(path[-1] - q))) < SETTLE_RAD:
                        break
                    if (k - last) * dt > SETTLE_TIMEOUT_S:
                        raise RuntimeError(f"did not settle on the path's end ({np.degrees(lag):.2f} deg off)")
                arm.speedJ(servo.velocity(target, q, now).tolist(), now + TICK_S)
                time.sleep(max(0.0, TICK_S - (time.now() - now)))
        finally:
            for _ in range(5):  # the slew limiter brings qd to zero
                arm.speedJ([0.0] * 7, time.now() + TICK_S)
                time.sleep(TICK_S)
        logger.info("path done, {} waypoints", last)

    def opening(self) -> float:
        """Measured gripper opening; waits for the first feedback (about 2 Hz) after a start.

        Raises:
            RuntimeError: No gripper feedback within 3 s.
        """
        from rio_hw import time

        deadline = time.now() + 3.0
        while True:
            state = self.env.robot.gripper.get_state()
            if isinstance(state, dict) and "gripper_position" in state:
                return float(np.asarray(state["gripper_position"]).reshape(-1)[0])
            if time.now() > deadline:
                raise RuntimeError("no gripper feedback")
            time.sleep(0.1)

    def set_opening(self, opening: float, wait_s: float) -> None:
        from rio_hw import time

        self.env.robot.move_gripper(float(opening), time.now() + 0.2)
        time.sleep(wait_s)


def world_point(frames: Frames, cal: CameraCalibration) -> np.ndarray:
    """A fixed camera's centre in the world."""
    assert cal.base_from_camera is not None
    return frames.to_world(cal.base_from_camera)[:3, 3]


def pose_text(pose: dict) -> str:
    """``x, y, z`` and roll/pitch/yaw of a GaP ``Se3`` dict, for the log."""
    m = from_se3(pose)
    rpy = Rotation.from_matrix(m[:3, :3]).as_euler("xyz", degrees=True)
    return f"xyz={np.round(m[:3, 3], 3).tolist()} rpy={np.round(rpy, 1).tolist()}"


def save_frames(folder: Path, observation: dict, prefix: str = "") -> None:
    """Write each camera of an observation as ``<prefix><role>.png`` (for the log)."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for cam in observation["cameras"]:
        Image.fromarray(np.asarray(cam["rgb"], dtype=np.uint8)).save(folder / f"{prefix}{cam['name']}.png")
