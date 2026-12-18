# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Rollout of the sim-trained RL student (``kassow_rl_policy``, 2026-11-30) on the Kassow cell.

The student reads three RGB cameras and the joints at 20 Hz and returns a joint position target and an AG-105
opening (``policy.StudentPolicy`` of the package, unchanged). The arm runs rio's ``joint_vel`` controller: a 100 Hz
follower turns the newest 20 Hz target into joint velocities, as a PD set-point would in the sim (each target is
reached within its 50 ms step, nothing is smoothed). Commands::

    uv run python -m rio.apps.kassow.rl check          # package selftest on the GPU, no hardware
    uv run python -m rio.apps.kassow.rl home           # moveJ to home, gripper 705 per mille (110 mm), one frame per camera
    uv run python -m rio.apps.kassow.rl dry            # cameras + arm state, step() at 20 Hz, nothing sent
    uv run python -m rio.apps.kassow.rl run --note ..  # start moveJ, then the student for --seconds

Only GPU ``--gpu`` (default 1) is used. KassowArm limits for this runner only: ``max_joint_accel`` 5 rad/s^2 (the
sim's limiter), ``max_motor_speed`` 1.5 rad/s (the student moves up to 1.4 rad/s), no low-pass. Nothing in rio-hw or
the GaP runner changes. Logs go to ``experiments/rl/<time>_<command>/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tyro
from loguru import logger

from rio.apps.kassow.camera_calibration import CameraCalibration, load_camera_calibrations
from rio.apps.kassow.experiments import experiments_root
from rio.apps.kassow.gripper import PolicyGripper

ROLES = ("overview", "jev", "wrist")
CAMERA_ADDRS = {"wrist": "127.0.0.1:5160", "overview": "127.0.0.1:5161", "jev": "127.0.0.1:5162"}
JEV_COLOR = {"exposure": 166.0, "gain": 64.0, "white_balance": 4600.0}
"""The jev colour the GaP series held (``gap.run.JEV_COLOR``), so both policies see the same camera settings."""
HOME_Q = np.array([5.4489, 0.0628, 3.1436, 2.4963, -0.1175, 0.3172, 1.6048])
"""Start pose of every sim episode (README section 5), the GaP home."""
HOME_OPENING = 0.705
"""Gripper opening at the start pose: 705 per mille, 110 mm between the pads (67 mm in the AG95 packages' widths)."""
STUDENT_SHA256_PREFIXES = {
    "f4273c7d": "student1 (2026-11-30)",
    "c4d4076e": "student2 (2026-12-03)",
    "59593910": "kassow_s4_avg3 + guard (kos1tv, 2026-12-03)",
    "580136d1": "kassow_s4 avg of r1..r4 + guard, v3 (kos1tv, 2026-12-03 evening)",
    "0afa3cfc": "student5, avg of 300-360 min, 678 g object, crate-contact failures (2026-12-14)",
    "90851f2a": "student6, run student6b seed 1, avg of 720-760 min, pose randomisation (2026-12-17)",
    "aa7de69a": "student7, run student7_s3 at 620 min, trained with the fine zone, carton push = failure (2026-12-18)",
}
"""sha256 prefixes of the ``student.pt`` checkpoints the sim agent handed over."""
STEP_S = 0.05
FOLLOW_TICK_S = 0.01
LATE_STEP_S = 0.075
MAX_LATE_STEPS = 5
FLOOR_CLEARANCE_M = 0.02
HOME_LIFT_STEP_M = 0.05
"""Largest single lift before the home moveJ: short moveJ steps stay close to a straight vertical line."""
RELEASE_WIDTH_M = 0.03
GRIPPER_DEADBAND_M = 0.005
"""Send a new gripper target only when the student's opening moved this far from the last one sent: each new Modbus
target restarts the gripper's move, and 20 Hz updates kept it from getting anywhere (sim agent, 2026-11-30)."""
DEFAULT_PACKAGE = Path.home() / "rl_policy_student7_2026-12-18" / "kassow_rl_policy_student7"


@dataclass
class Args:
    """RL student rollout on the Kassow cell."""

    command: tyro.conf.Positional[Literal["check", "home", "dry", "run"]] = "check"
    package: Path = DEFAULT_PACKAGE
    """The unpacked ``kassow_rl_policy`` folder (policy.py, student.pt, limits.json, selftest/)."""
    gpu: int = 1
    """nvidia-smi index of the only GPU this runner may use."""
    seconds: float = 20.0
    """dry / run: length of the 20 Hz loop (student2 AGENT_README: 20 s per trial)."""
    delay_steps: int = 0
    """Command buffer of ``StudentPolicy`` (student5 is trained for 0-50 ms command latency: 0; student2: 1)."""
    note: str = ""
    """run: the operator's description of the start state (tilt, ...), stored in ``manifest.json``."""
    start: bool = True
    """run: moveJ to the home pose and open the gripper to ``HOME_OPENING`` before the loop."""
    home_joint_speed: float = 0.15
    home_lift_m: float | None = 0.40
    """Before the home moveJ, raise the TCP straight up to this height above the table (the direct moveJ from the
    carton ran through the crate wall on 2026-12-15; at 318 mm it still touched the rim), then moveJ to the same
    height above home and go straight down. None: direct moveJ."""
    max_joint_accel: float = 1.5
    """KassowArm ``qd`` slew limit for this runner (student2 AGENT_README: 1.5, only a safety net above its 1.2)."""
    max_joint_speed: float = 0.4
    """KassowArm ``max_motor_speed`` for this runner (student2 AGENT_README: 0.4, above its own 0.32)."""
    brake_accel: float | None = None
    """Slow mode: cap the follower's speed so the arm can stop before each target at this deceleration (rad/s^2);
    use about 0.8 x ``max_joint_accel``. None: off (the targets are followed as the sim's PD would)."""
    gripper_deadband_m: float = 0.0
    """Smallest change of the student's opening (m) that is sent to the gripper. student2 needs 0 (the package
    quantises its continuous opening itself); student1 needs ``GRIPPER_DEADBAND_M``."""
    jev_clearance_m: float | None = 0.28
    """Stop when the arm's centre line (base..flange..TCP, measured or target) comes closer to the jev camera centre
    (GaP runner: 0.28 m, contact at 0.19 m on 2026-11-16; the student touched it on 2026-12-04). None: off."""
    gripper_latch: bool = False
    """Drive the gripper open (``HOME_OPENING``) / pre-grasp (30 mm, only before the first grasp) / shut from the raw
    action with hysteresis (``GripperLatch``) instead of the package's continuous opening."""
    grip_shut_below_m: float = 0.012
    """Shut when the student's raw opening stays below this for ``grip_shut_steps`` steps."""
    grip_open_above_m: float = 0.045
    """Open when the raw opening stays above this for ``grip_open_steps`` steps."""
    grip_pre_width_m: float | None = None
    """Pre-grasp opening before the first grasp (30 mm in run 13:44: the fingers pushed the carton away). None: pure
    open / shut (operator request 2026-12-03)."""
    grip_shut_max_tcp_m: float | None = 0.2
    """Shut only with the measured TCP below this height (grasps of 3 Dec at 136-176 mm; with a 45 mm pre-grasp the
    student asks for < 12 mm at 245 mm to reach its usual ~30 mm). None: no height condition."""
    grip_shut_steps: int = 2
    grip_open_steps: int = 3
    grip_min_shut_s: float = 0.8
    """Stay shut at least this long (the gripper needs ~0.75 s from 705 per mille to shut)."""
    follow_kp: float = 10.0
    """Follower gain (1/s) that pulls the arm back onto the interpolated target."""
    follow_max_correction: float = 0.15
    """Bound of the follower's correction (rad/s)."""
    jev_fps: int = 15
    """jev camera rate. The GaP runner uses 6 (USB 2); the student was trained with images at most 100 ms old."""
    jev_auto_color: bool = False
    jev_exposure: float = 260.0
    """jev exposure with the GaP gain and white balance. 260 matches the brightness of the package's selftest images
    on 2026-12-03 (GaP's 166 gave a third darker images that day)."""
    record_video: bool = True
    proprio_hz: float = 50.0
    clear_alarms: bool = False
    mw: str = "Thread"
    takeover: bool = False
    """run / dry: operator takeover with the Vive tracker (``rl/takeover.py``): ``c`` takes over / clutch, ``r`` (Quest B)
    hands back, Space / PageUp / PageDown / Quest trigger and grip move the gripper, ``q`` ends the run."""
    takeover_keyboard: bool = True
    """Read the takeover keys from this terminal as well (needs a terminal on stdin). In ``dry`` the operator's
    targets are computed and logged but, like the student's, not sent."""
    takeover_max_pos_speed: float = 0.15
    """TCP speed limit of the operator's clutch (m/s); the Vive teleop default is 0.45."""
    takeover_yaw_file: Path = Path("vive_yaw_cal.json")
    """Vive-to-robot yaw of the Vive teleop (``uv run -m rio.apps.kassow.teleop --calibrate-yaw``)."""
    takeover_xr_url: str = "http://127.0.0.1:8770"
    """XR server for the Quest controller buttons (thumbstick = c, B = hand back); empty: off."""


# --- GPU and package -----------------------------------------------------------------------------------------------


def pin_gpu(index: int) -> str:
    """Make GPU ``index`` (nvidia-smi numbering) the only visible CUDA device; return its UUID.

    Must run before torch is imported.
    """
    if "torch" in sys.modules:
        raise RuntimeError("pin_gpu must run before torch is imported")
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout
    uuids = {int(i): u.strip() for i, u in (line.split(",") for line in out.strip().splitlines())}
    if index not in uuids:
        raise SystemExit(f"no GPU {index} (found {sorted(uuids)})")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    return uuids[index]


def check_gpu(uuid: str) -> str:
    """Confirm torch sees exactly the pinned GPU; return its name."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit(f"expected one visible CUDA device, torch sees {torch.cuda.device_count()}")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid) not in uuid:
        raise SystemExit(f"torch runs on {props.uuid}, not the pinned {uuid}")
    return props.name


def load_package(folder: Path) -> tuple[Any, str]:
    """Import the package's ``policy`` module; return it and the checkpoint's sha256."""
    folder = folder.expanduser().resolve()
    for name in ("policy.py", "student.pt", "limits.json"):
        if not (folder / name).exists():
            raise SystemExit(f"{folder} has no {name}")
    digest = hashlib.sha256((folder / "student.pt").read_bytes()).hexdigest()
    if digest[:8] not in STUDENT_SHA256_PREFIXES:
        raise SystemExit(f"student.pt sha256 {digest[:12]}... is none of the known {sorted(STUDENT_SHA256_PREFIXES)}")
    sys.path.insert(0, str(folder))
    import policy  # ty: ignore[unresolved-import]  # the package's reference implementation

    return policy, digest


# --- following the 20 Hz targets -----------------------------------------------------------------------------------


class TargetFollower:
    """Turns 20 Hz joint position targets into 100 Hz joint velocities (``joint_vel`` controller).

    Each new target is reached along a straight line within one control step, like a PD set-point in the sim:
    ``qd = (target - previous) / step + clip(kp * (reference - q))``. Between targets the arm holds the last one.

    Args:
        q0: Measured joints when the follower starts; the first reference.
        kp: Gain of the correction toward the reference (1/s).
        max_correction: Bound of the correction (rad/s).
        max_speed: Bound of the commanded joint speed (rad/s).
        step_s: Spacing of the targets (s).
        brake_accel: When set, never faster than the arm can stop before the newest target at this deceleration
            (``|qd| <= sqrt(2 * brake_accel * |target - q|)``), so a slew-limited arm cannot overshoot it.
    """

    def __init__(
        self,
        q0: np.ndarray,
        kp: float,
        max_correction: float,
        max_speed: float,
        step_s: float = STEP_S,
        brake_accel: float | None = None,
    ):
        self.kp, self.max_correction, self.max_speed, self.step_s = kp, max_correction, max_speed, step_s
        self.brake_accel = brake_accel
        q0 = np.asarray(q0, dtype=float)
        self._lock = threading.Lock()
        self._prev, self._target, self._t_set = q0.copy(), q0.copy(), -np.inf

    def set_target(self, target: np.ndarray, now: float) -> None:
        """Take the newest target; the line starts where the reference stands now."""
        with self._lock:
            self._prev = self._reference(now)
            self._target = np.asarray(target, dtype=float).copy()
            self._t_set = now

    def _reference(self, now: float) -> np.ndarray:
        frac = min(1.0, max(0.0, (now - self._t_set) / self.step_s))
        return self._prev + frac * (self._target - self._prev)

    def velocity(self, q: np.ndarray, now: float) -> np.ndarray:
        """Joint velocity for this tick from the measured joints ``q``."""
        with self._lock:
            ref = self._reference(now)
            moving = now - self._t_set < self.step_s
            ff = (self._target - self._prev) / self.step_s if moving else np.zeros_like(ref)
            target = self._target.copy()
        q = np.asarray(q, dtype=float)
        corr = np.clip(self.kp * (ref - q), -self.max_correction, self.max_correction)
        qd = np.clip(ff + corr, -self.max_speed, self.max_speed)
        if self.brake_accel is not None:
            cap = np.sqrt(2.0 * self.brake_accel * np.abs(target - q))
            qd = np.clip(qd, -cap, cap)
        return qd


class FollowerThread(threading.Thread):
    """Sends the follower's velocity to the arm every ``FOLLOW_TICK_S`` until stopped; zeros on the way out."""

    def __init__(self, arm: Any, follower: TargetFollower) -> None:
        super().__init__(name="rl-follower", daemon=True)
        self.arm, self.follower = arm, follower
        self.stop_event = threading.Event()
        self.error: BaseException | None = None

    def run(self) -> None:
        from rio_hw import time as rtime

        try:
            while not self.stop_event.is_set():
                now = rtime.now()
                state = self.arm.get_state()
                if int(state.get("alarm_code", 0) or 0):
                    raise RuntimeError(f"KORD alarm 0x{int(state['alarm_code']):08x}")
                qd = self.follower.velocity(np.asarray(state["joint_q"], dtype=float), time.perf_counter())
                self.arm.speedJ(qd.tolist(), now + FOLLOW_TICK_S)
                rtime.sleep(max(0.0, FOLLOW_TICK_S - (rtime.now() - now)))
        except BaseException as error:  # the main loop checks it every step
            self.error = error
        finally:
            for _ in range(10):  # the slew limiter brings qd to zero
                self.arm.speedJ([0.0] * 7, rtime.now() + FOLLOW_TICK_S)
                rtime.sleep(FOLLOW_TICK_S)


# --- cameras and robot ---------------------------------------------------------------------------------------------


@contextmanager
def cameras(calibrations: dict[str, CameraCalibration], args: Args, video_dir: Path | None):
    """Start the three RealSense nodes; yield ``latest(role) -> (rgb, age_s)`` (newest frame, never waits)."""
    from rio_hw import time as rtime
    from rio_hw.middleware import ServerManager

    from rio.apps.kassow.jev_ask import CAMERA_WARMUP_S, fresh_frame
    from rio.cfg import Camera
    from rio.envs.factory import make_cameras

    fps = {"wrist": 15, "overview": 15, "jev": args.jev_fps}
    specs = {
        role: Camera(
            addr=CAMERA_ADDRS[role],
            cam_type="Realsense",
            serial=calibrations[role].serial,
            model="D400",
            enable_depth=False,
            hardware_reset=False,
            freq=fps[role],
            resolution=(calibrations[role].height, calibrations[role].width),
            resolution_depth=(calibrations[role].height, calibrations[role].width),
        )
        for role in ROLES
    }
    servers, clients = make_cameras(args.mw, specs)
    with ExitStack() as stack:
        stack.enter_context(ServerManager(args.mw, list(servers.values())))
        live = {role: stack.enter_context(clients[role]()) for role in ROLES}
        if not args.jev_auto_color:
            live["jev"].set_exposure(args.jev_exposure, JEV_COLOR["gain"])
            live["jev"].set_white_balance(JEV_COLOR["white_balance"])
        for cam in live.values():
            fresh_frame(cam, max_age_s=1.0)
        rtime.sleep(CAMERA_WARMUP_S)
        if video_dir is not None:
            from rio.data.video_record import CameraVideoRecorder

            for role, cam in live.items():
                stack.enter_context(CameraVideoRecorder(cam, video_dir / f"{role}.mp4", fps=fps[role]))

        def latest(role: str) -> tuple[np.ndarray, float]:
            state = live[role].get_state()
            color = state.get("color") if isinstance(state, dict) else None
            stamp = (state.get("camera_receive_timestamp") or state.get("timestamp")) if isinstance(state, dict) else None
            if color is None or not stamp:
                raise RuntimeError(f"{role} camera has no frame")
            return np.asarray(color)[..., :3].astype(np.uint8), float(rtime.now() - float(stamp))

        try:
            yield latest
        finally:
            if not args.jev_auto_color:
                live["jev"].set_exposure()
                live["jev"].set_white_balance()
                rtime.sleep(1.0)


@contextmanager
def live_env(args: Args):
    """Arm (``joint_vel``, this runner's limits) and AG-105 gripper (30 Hz feedback); no cameras, keyboard or recorder."""
    from rio_hw.middleware import ServerManager

    from rio.apps.kassow.orchestrator.actions import Args as OrchestratorArgs
    from rio.apps.kassow.orchestrator.actions import station_cfg
    from rio.envs.env import make_env

    station = station_cfg(OrchestratorArgs(mw=args.mw))
    station.cameras = {}
    station.teleop_keyboard = None
    station.recorder = None
    station.arm_cfg.robot_controller = "joint_vel"
    station.arm_cfg.max_joint_accel = args.max_joint_accel
    station.arm_cfg.max_motor_speed = args.max_joint_speed
    station.arm_cfg.lowpass_alpha = None
    station.arm_cfg.clear_alarms_on_start = args.clear_alarms
    station.gripper_cfg.feedback_freq = 30.0  # the server loop's rate; the gripper answers at ~62 Hz (2026-12-18)
    servers, _, env = make_env(station)
    with ServerManager(args.mw, list(servers.values())), env:
        yield env


GRIPPER_STALE_S = 2.0
"""Abort when the gripper server publishes no new state for this long: on 2026-12-03 11:42 its loop hung after the start and
the student's 13 "shut" commands never reached the gripper. A single missed Modbus reply blocks the server for ~0.53 s
and it then goes on (2026-12-18, twice with student7), so 0.5 s aborted healthy runs."""


class GripperLatch:
    """Three-state gripper command from the student's raw gripper action (operator request 2026-12-03).

    The student's continuous opening jumps between ~5 and ~75 mm every few steps; the gripper restarts its ramp on each
    new target and never finishes a grasp. Thresholds from the raw openings of runs 13:29, 13:32 and 13:39: approach
    20-45 mm, grasp intent < 12 mm, release / hover > 45 mm. Recorded actions: 51-75 changes per run -> 5-7.
    """

    def __init__(self, args: Args, gripper: PolicyGripper) -> None:
        self.args = args
        self.gripper = gripper
        self.WIDTH_M = {"open": gripper.width(HOME_OPENING), "pre": 0.030, "shut": 0.0}
        """Openings in the package's widths (m)."""
        self.state = "open"
        self.grasped = False
        self.shut_t = 0.0
        self.n_shut = self.n_open = self.n_pre = 0

    def update(self, action: np.ndarray, t: float, tcp_height_m: float) -> float:
        """Return the opening (m) to send for this step; ``tcp_height_m`` is the measured TCP height."""
        a = self.args
        raw = (float(np.clip(action[7], -1.0, 1.0)) + 1.0) / 2.0 * self.gripper.full_open_m
        self.n_shut = self.n_shut + 1 if raw < a.grip_shut_below_m else 0
        self.n_open = self.n_open + 1 if raw > a.grip_open_above_m else 0
        self.n_pre = self.n_pre + 1 if a.grip_shut_below_m <= raw <= a.grip_open_above_m else 0
        new = self.state
        low = a.grip_shut_max_tcp_m is None or tcp_height_m < a.grip_shut_max_tcp_m
        if self.state != "shut" and self.n_shut >= a.grip_shut_steps and low:
            new, self.shut_t = "shut", t
        elif self.state == "shut" and self.n_open >= a.grip_open_steps and t - self.shut_t >= a.grip_min_shut_s:
            new, self.grasped = "open", True
        elif self.state == "open" and a.grip_pre_width_m is not None and not self.grasped and self.n_pre >= a.grip_open_steps:
            new = "pre"
        if new != self.state:
            logger.info("gripper {} -> {} at {:.2f} s (raw {:.1f} mm)", self.state, new, t, 1000 * raw)
            self.state = new
        if self.state == "pre":
            return float(a.grip_pre_width_m or self.WIDTH_M["open"])
        return self.WIDTH_M[self.state]


class GripperWatch:
    """Raise when the gripper server's state timestamp stops advancing."""

    def __init__(self) -> None:
        self.last: float | None = None
        self.since = time.monotonic()

    def check(self, state: dict) -> None:
        if "timestamp" not in state:
            raise RuntimeError("gripper state has no timestamp; cannot watch the gripper server")
        stamp = float(np.asarray(state["timestamp"]).reshape(-1)[0])
        now = time.monotonic()
        if stamp != self.last:
            self.last, self.since = stamp, now
        elif now - self.since > GRIPPER_STALE_S:
            raise RuntimeError(f"gripper state frozen for {now - self.since:.1f} s (gripper server hung)")


def policy_gripper(policy_module: Any) -> PolicyGripper:
    """The gripper the package was trained with (``GRIPPER_MODEL`` in its ``policy.py``; none: AG95 widths)."""
    gripper = PolicyGripper.from_model(getattr(policy_module, "GRIPPER_MODEL", None))
    if gripper.legacy_ag95:
        logger.warning("package widths are AG95 widths ({}): sent as width / 0.095, as before 2026-12-18", gripper.model)
    return gripper


def gripper_width_m(env: Any, gripper: PolicyGripper, watch: GripperWatch | None = None) -> float:
    """Measured opening as the package's jaw width (m); waits up to 3 s for the first feedback."""
    deadline = time.monotonic() + 3.0
    while True:
        state = env.robot.gripper.get_state()
        if isinstance(state, dict) and "gripper_position" in state:
            if watch is not None:
                watch.check(state)
            return gripper.width(float(np.asarray(state["gripper_position"]).reshape(-1)[0]))
        if time.monotonic() > deadline:
            raise RuntimeError("no gripper feedback")
        time.sleep(0.05)


def tcp_floor_check():
    """``z(q) -> TCP height above the table``, ``c(q) -> clearance of the arm's centre line to the jev camera`` and
    ``lift(q, dz) -> joints with the TCP dz higher, same orientation`` (None when the IK misses by > 2 mm / 1 deg).

    Both from the GaP package's kinematics (TCP 0.242 m), as the README asks; the jev camera's centre is rio's
    packaged calibration. On 2026-12-04 the student swung the grasped carton into the jev camera (contact).
    """
    from rio.apps.kassow.gap.cell import Guard, _distance_to_polyline, corrected_kin_class, world_point
    from rio.apps.kassow.gap.run import load_script_module
    from rio.apps.kassow.gap.twin import TCP_OFFSET_M, Frames, kassow_task_module, package_dir, scene_data
    from rio.apps.kassow.gap.workflow import install_shims

    folder = package_dir(None)
    graph = folder / "gap" / "graphs" / "insert_v2" / "scripts"
    install_shims(kassow_task_module(folder))
    sys.path.insert(0, str(folder / "gap"))
    sys.path.insert(0, str(graph))
    kin_module = load_script_module(graph / "kin.py", "kin")
    if not np.isclose(float(kin_module.TCP_OFFSET[2]), TCP_OFFSET_M):
        raise SystemExit(f"GaP package TCP {kin_module.TCP_OFFSET[2]} m, expected {TCP_OFFSET_M}")
    kin_module.Kassow = corrected_kin_class(kin_module.Kassow)
    kin = kin_module.kassow()
    frames = Frames.from_scene(scene_data(folder))
    table = frames.table_height_m
    jev = next(cal for cal in load_camera_calibrations().values() if cal.role == "jev")
    camera = world_point(frames, jev)
    chain = Guard(kin, [], floor_z=table).chain

    def height(q: np.ndarray) -> float:
        p, _ = kin.tcp(np.asarray(q, dtype=float))
        return float(p[2]) - table

    def clearance(q: np.ndarray) -> float:
        return _distance_to_polyline(camera, chain(np.asarray(q, dtype=float)))

    def lift(q: np.ndarray, dz: float) -> np.ndarray | None:
        q = np.asarray(q, dtype=float)
        p, r = kin.tcp(q)
        q_goal, pos_err, rot_err = kin.ik(np.asarray(p, dtype=float) + np.array([0.0, 0.0, dz]), r, q)
        if pos_err > 0.002 or rot_err > np.radians(1.0) or np.abs(np.asarray(q_goal) - q).max() > 0.5:
            return None
        return np.asarray(q_goal, dtype=float)

    return height, clearance, lift


# --- the loop ------------------------------------------------------------------------------------------------------


def run_loop(
    args: Args, policy_module: Any, env: Any | None, latest, log_dir: Path, takeover: Any | None = None
) -> dict[str, Any]:
    """20 Hz: images + joints -> ``step()`` -> checks -> follower and gripper (not with ``env`` None or dry).

    With ``takeover`` (``RlTakeover``), the operator's target replaces the student's while they drive; the student
    keeps stepping on live observations and its state follows the operator's command (``sync_policy``).
    """
    import torch

    from rio.apps.kassow.rl.takeover import sync_policy
    from rio.data.dagger import ControlSource, control_summary

    dry = args.command == "dry" or env is None
    folder = args.package.expanduser().resolve()
    pi = policy_module.StudentPolicy(folder / "student.pt", device="cuda", delay_steps=args.delay_steps)
    limits = json.loads((folder / "limits.json").read_text())
    low = np.array([limits[f"joint{i}"][0] for i in range(7)])
    high = np.array([limits[f"joint{i}"][1] for i in range(7)])
    reach = 0.16 + 0.08 * args.delay_steps
    tcp_height, jev_clearance, _ = tcp_floor_check()

    watch = GripperWatch()
    gripper = policy_gripper(policy_module)

    def read() -> tuple[np.ndarray, np.ndarray, float]:
        if env is None:
            return HOME_Q.copy(), np.zeros(7), gripper.width(HOME_OPENING)
        state = env.robot.arm.get_state()
        if int(state.get("alarm_code", 0) or 0):
            raise RuntimeError(f"KORD alarm 0x{int(state['alarm_code']):08x}")
        return np.asarray(state["joint_q"], float), np.asarray(state["joint_qd"], float), gripper_width_m(env, gripper, watch)

    q0, _, w0 = read()
    # The first CUDA call takes ~270 ms; warm up on live images, then start the episode fresh.
    pi.reset(q0, w0)
    pi.step({role: latest(role)[0] for role in ROLES}, q0, np.zeros(7), w0)
    torch.cuda.synchronize()
    pi.reset(q0, w0)
    follower = TargetFollower(
        q0, args.follow_kp, args.follow_max_correction, args.max_joint_speed, brake_accel=args.brake_accel
    )
    thread = None
    if not dry:
        thread = FollowerThread(env.robot.arm, follower)
        thread.start()
    keys = ("t", "q", "qd", "width", "action", "target", "newest_target", "width_cmd", "loop_ms", "infer_ms", "image_age_s",
            "tcp_height_m", "images", "self_distance_m", "decided", "sent_action", "jev_clearance_m",
            "control_source")  # fmt: skip
    log: dict[str, list] = {k: [] for k in keys}
    late, closed_once, release_s, reason = 0, False, None, "time"
    gripper_sent: float | None = None
    latch = GripperLatch(args, gripper) if args.gripper_latch else None
    t_start = time.perf_counter()
    next_t = t_start
    logger.info("loop {} s, {}, start q {}", args.seconds, "DRY" if dry else "MOVING", np.round(q0, 4).tolist())
    try:
        while time.perf_counter() - t_start < args.seconds:
            t0 = time.perf_counter()
            if thread is not None and thread.error is not None:
                raise RuntimeError(f"follower stopped: {thread.error}")
            q, qd, width = read()
            if takeover is not None and takeover.poll(q, width, time.perf_counter()) == "quit":
                raise KeyboardInterrupt
            frames = {role: latest(role) for role in ROLES}
            images = {role: frame for role, (frame, _) in frames.items()}
            ages = np.array([frames[role][1] for role in ROLES])
            ti = time.perf_counter()
            target, width_cmd, info = pi.step(images, q, qd, width)
            source = ControlSource.POLICY
            if takeover is not None and takeover.operator_driving:
                source = ControlSource.HUMAN
                target, width_cmd = takeover.command(q, STEP_S, time.perf_counter())
                sync_policy(pi, policy_module, target, width_cmd)
            elif latch is not None:
                width_cmd = latch.update(info["action"], time.perf_counter() - t_start, tcp_height(q))
            torch.cuda.synchronize()
            infer_ms = 1000 * (time.perf_counter() - ti)
            height = tcp_height(target)
            if np.any(np.abs(target - q) > reach) or np.any(target < low) or np.any(target > high):
                raise RuntimeError(
                    f"step {pi.t}: target {np.round(target, 3).tolist()} fails the checks (q {np.round(q, 3).tolist()})"
                )
            measured_height = tcp_height(q)
            if measured_height < FLOOR_CLEARANCE_M:
                raise RuntimeError(f"step {pi.t}: the TCP is {1000 * measured_height:.0f} mm above the table (< 20)")
            if height < FLOOR_CLEARANCE_M:
                raise RuntimeError(f"step {pi.t}: target puts the TCP {1000 * height:.0f} mm above the table (< 20)")
            clear = min(jev_clearance(q), jev_clearance(target))
            if args.jev_clearance_m is not None and clear < args.jev_clearance_m:
                raise RuntimeError(
                    f"step {pi.t}: arm {1000 * clear:.0f} mm from the jev camera (< {1000 * args.jev_clearance_m:.0f})"
                )
            if not dry:
                follower.set_target(target, time.perf_counter())
                if gripper_sent is None or abs(width_cmd - gripper_sent) > args.gripper_deadband_m:
                    env.robot.move_gripper(gripper.opening(width_cmd), _rt_now() + 0.05)
                    gripper_sent = width_cmd
            elapsed = time.perf_counter() - t_start
            closed_once |= width < RELEASE_WIDTH_M
            if closed_once and release_s is None and width_cmd > RELEASE_WIDTH_M:
                release_s = elapsed
                logger.info("release commanded at {:.2f} s", release_s)
            loop_ms = 1000 * (time.perf_counter() - t0)
            late = late + 1 if loop_ms > 1000 * LATE_STEP_S else 0
            if late >= MAX_LATE_STEPS:
                raise RuntimeError(f"{MAX_LATE_STEPS} late steps in a row")
            row = {"t": elapsed, "q": q, "qd": qd, "width": width, "action": info["action"], "target": target,
                   "newest_target": info["newest_target"], "width_cmd": width_cmd, "loop_ms": loop_ms,
                   "infer_ms": infer_ms, "image_age_s": ages, "tcp_height_m": height, "images": info["images"],
                   "jev_clearance_m": clear, "control_source": np.int8(source),
                   "self_distance_m": np.nan if info.get("self_distance") is None else info["self_distance"],
                   "decided": bool(info.get("decided", True)),
                   "sent_action": info.get("sent_action", info["action"])}  # fmt: skip
            for k, v in row.items():
                log[k].append(v)
            if pi.t % 20 == 1:
                logger.info("t {:.2f} s loop {:.1f} ms infer {:.1f} ms ages {} ms width {:.3f}->{:.3f} m {}", elapsed,
                            loop_ms, infer_ms, np.round(1000 * ages).astype(int).tolist(), width, width_cmd,
                            source.name)  # fmt: skip
            next_t += STEP_S
            time.sleep(max(0.0, next_t - time.perf_counter()))
    except KeyboardInterrupt:
        reason = "operator"
        logger.warning("stopped by the operator")
    except Exception as error:
        reason = f"error: {error}"
        logger.error("stopped: {}", error)
    finally:
        if thread is not None:
            thread.stop_event.set()
            thread.join(timeout=2.0)
        np.savez_compressed(log_dir / "log.npz", **{k: np.asarray(v) for k, v in log.items()})  # ty: ignore[invalid-argument-type]
    loop = np.asarray(log["loop_ms"]) if log["loop_ms"] else np.zeros(1)
    ages = np.asarray(log["image_age_s"]) if log["image_age_s"] else np.zeros((1, 3))
    infer = np.asarray(log["infer_ms"]) if log["infer_ms"] else np.zeros(1)
    return {
        "steps": len(log["t"]), "seconds": log["t"][-1] if log["t"] else 0.0, "release_s": release_s, "dry": dry,
        "end": reason, "delay_steps": args.delay_steps, "loop_ms_p50": float(np.median(loop)),
        "loop_ms_max": float(loop.max()), "infer_ms_p50": float(np.median(infer)), "infer_ms_max": float(infer.max()),
        "image_age_ms_p50": {r: float(1000 * np.median(ages[:, i])) for i, r in enumerate(ROLES)},
        "image_age_ms_max": {r: float(1000 * np.max(ages[:, i])) for i, r in enumerate(ROLES)},
        "min_tcp_height_mm": float(1000 * min(log["tcp_height_m"])) if log["tcp_height_m"] else None,
        "control": control_summary(np.asarray(log["control_source"]), fps=1.0 / STEP_S) if takeover else None,
    }  # fmt: skip


def _rt_now() -> float:
    from rio_hw import time as rtime

    return rtime.now()


# --- commands ------------------------------------------------------------------------------------------------------


def command_check(args: Args) -> bool:
    """The package's selftest on the pinned GPU."""
    selftest = args.package.expanduser() / "selftest" / "selftest.py"
    result = subprocess.run([sys.executable, str(selftest), "--device", "cuda"], check=False)
    return result.returncode == 0


def command_rollout(args: Args, uuid: str, gpu_name: str) -> bool:
    """``dry``: cameras and arm state, nothing sent. ``run``: start moveJ, then the student."""
    from rio.apps.kassow.gap.record import ProprioRecorder, write_manifest

    policy_module, digest = load_package(args.package)
    gripper = policy_gripper(policy_module)
    log_dir = experiments_root() / "rl" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.command}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(log_dir / "run.log", level="INFO")
    calibrations = {cal.role: cal for cal in load_camera_calibrations().values()}
    write_manifest(log_dir, args, args.package.expanduser().resolve(), {
        "student_sha256": digest, "gpu": {"index": args.gpu, "uuid": uuid, "name": gpu_name},
        "home_q": HOME_Q, "home_opening": HOME_OPENING, "gripper": gripper.describe(),
        "jev_color": None if args.jev_auto_color else {**JEV_COLOR, "exposure": args.jev_exposure},
        "camera_serials": {r: calibrations[r].serial for r in ROLES},
        "kassow_arm": {"controller": "joint_vel", "max_joint_accel": args.max_joint_accel,
                       "max_motor_speed": args.max_joint_speed, "lowpass_alpha": None},
        "follower": {"kp": args.follow_kp, "max_correction": args.follow_max_correction, "tick_s": FOLLOW_TICK_S,
                     "brake_accel": args.brake_accel},
        "gripper_deadband_m": args.gripper_deadband_m,
        "gripper_latch": args.gripper_latch, "grip_shut_below_m": args.grip_shut_below_m,
        "grip_open_above_m": args.grip_open_above_m, "grip_pre_width_m": args.grip_pre_width_m,
        "grip_shut_max_tcp_m": args.grip_shut_max_tcp_m,
        "grip_shut_steps": args.grip_shut_steps,
        "grip_open_steps": args.grip_open_steps, "grip_min_shut_s": args.grip_min_shut_s,
    })  # fmt: skip
    started = time.time()
    summary: dict[str, Any]
    with ExitStack() as stack:
        env = stack.enter_context(live_env(args))
        if args.command == "run" and args.record_video:
            stack.enter_context(ProprioRecorder(env, log_dir / "proprio.npz", hz=args.proprio_hz))
        video = log_dir / "video" if args.command == "run" and args.record_video else None
        latest = stack.enter_context(cameras(calibrations, args, video))
        if args.command == "home":
            import cv2

            landed = move_to_home(env, args)
            frames_dir = log_dir / "frames"
            frames_dir.mkdir(exist_ok=True)
            for role in ROLES:
                rgb, _ = latest(role)
                cv2.imwrite(str(frames_dir / f"{role}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            summary = {"end": "time" if landed else "start pose not reached",
                                       "gripper_width_m": gripper_width_m(env, gripper)}  # fmt: skip
        elif args.command == "run" and args.start and not move_to_home(env, args):
            summary = {"end": "start pose not reached", "steps": 0}
        else:
            takeover = None
            if args.takeover and args.command in ("run", "dry"):
                from rio.apps.kassow.rl.takeover import open_takeover

                takeover = stack.enter_context(
                    open_takeover(
                        args.mw,
                        yaw_file=args.takeover_yaw_file,
                        open_width_m=gripper.width(HOME_OPENING),
                        close_width_m=0.0,
                        max_pos_speed=args.takeover_max_pos_speed,
                        keyboard=args.takeover_keyboard,
                        xr_url=args.takeover_xr_url,
                    )
                )
            summary = run_loop(args, policy_module, env, latest, log_dir, takeover=takeover)
    summary["wall_s"] = time.time() - started
    summary["note"] = args.note
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{args.command} {summary.get('end')}: {json.dumps(summary)} (log {log_dir})", flush=True)
    return summary.get("end") == "time"


def move_to_home(env: Any, args: Args) -> bool:
    """moveJ to the README's start pose and open the gripper to ``HOME_OPENING``."""
    from rio.apps.kassow import goto

    state = env.robot.arm.get_state()
    q = np.asarray(state["joint_q"], dtype=float)
    if args.home_lift_m is not None and np.degrees(np.abs(HOME_Q - q)).max() > 2.0:
        height, _, lift = tcp_floor_check()
        for _ in range(12):
            if (h := height(q)) >= args.home_lift_m:
                break
            # the direct moveJ from the carton to home runs through the crate wall (2026-12-15): rise first
            step = min(HOME_LIFT_STEP_M, args.home_lift_m - h + 0.005)
            logger.info("TCP {:.0f} mm above the table, lifting {:.0f} mm before the home moveJ", 1000 * h, 1000 * step)
            q_goal = lift(q, step)
            if q_goal is None:
                logger.error("no IK for the lift, home moveJ not started")
                return False
            pose = {"joint_q": q_goal, "eef_pose": state["eef_pose"]}
            if (
                goto.goto_home(env, pose, home_joint_speed=args.home_joint_speed, set_gripper=False)
                is not goto.MoveStatus.LANDED
            ):
                logger.error("lift failed, home moveJ not started")
                return False
            state = env.robot.arm.get_state()
            q = np.asarray(state["joint_q"], dtype=float)
        else:
            logger.error("TCP still below {:.0f} mm after 12 lifts, home moveJ not started", 1000 * args.home_lift_m)
            return False
        above = lift(HOME_Q, max(0.0, height(q) - height(HOME_Q)))
        if above is None:
            logger.error("no IK above home, home moveJ not started")
            return False
        logger.info("moveJ to {:.0f} mm above the table over home", 1000 * height(above))
        pose = {"joint_q": above, "eef_pose": state["eef_pose"]}
        if goto.goto_home(env, pose, home_joint_speed=args.home_joint_speed, set_gripper=False) is not goto.MoveStatus.LANDED:
            logger.error("moveJ above home failed")
            return False
        state = env.robot.arm.get_state()
        q = np.asarray(state["joint_q"], dtype=float)
    turn = np.degrees(np.abs(HOME_Q - q))
    logger.info("start moveJ to {} deg, largest change {:.1f} deg (J{})", np.degrees(HOME_Q).round(1).tolist(),
                turn.max(), int(turn.argmax()) + 1)  # fmt: skip
    home = {"joint_q": HOME_Q, "eef_pose": state["eef_pose"], "gripper": HOME_OPENING}
    status = goto.goto_home(env, home, home_joint_speed=args.home_joint_speed)
    logger.info("start moveJ: {}", status.name)
    time.sleep(1.0)  # the gripper reaches HOME_OPENING
    return status is goto.MoveStatus.LANDED


def main(args: Args) -> None:
    uuid = pin_gpu(args.gpu)
    gpu_name = check_gpu(uuid)
    logger.info("GPU {} ({}, {})", args.gpu, gpu_name, uuid)
    ok = command_check(args) if args.command == "check" else command_rollout(args, uuid, gpu_name)
    raise SystemExit(0 if ok else 1)


def cli() -> None:
    main(tyro.cli(Args))
