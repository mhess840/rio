"""Static poses for sim-vs-real image alignment: moveJ to joint poses from real runs, stop, save lossless frames.

The poses come from the 20 Hz logs of real student runs, thinned so that neighbouring poses differ by
``min_step_deg`` in some joint, and kept only where the arm stays clear of the jev camera, the table and the
carton. At every pose the arm stands still, then each camera's frames are written as PNG together with the
measured joint state, so the simulation can render the same pose without timing, blur or compression errors.

Usage::

    uv run python -m rio.apps.kassow.rl.static_poses plan --runs <run_dir> ...    # writes poses.json, no motion
    uv run python -m rio.apps.kassow.rl.static_poses run --poses <poses.json>     # moves the arm, records
"""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import tyro
from loguru import logger

from rio.apps.kassow.camera_calibration import PACKAGED_CALIBRATION_DIR, load_camera_calibrations
from rio.apps.kassow.experiments import experiments_root
from rio.apps.kassow.gripper import MODEL, PolicyGripper, width_m

from .run import (
    HOME_OPENING,
    HOME_Q,
    JEV_COLOR,
    ROLES,
    _rt_now,
    cameras,
    gripper_width_m,
    live_env,
    tcp_floor_check,
)
from .run import Args as RunArgs


@dataclass
class Args:
    """Static alignment poses on the Kassow cell."""

    command: tyro.conf.Positional[Literal["plan", "run"]] = "plan"
    runs: list[Path] = field(default_factory=list)
    """plan: run folders with ``log.npz`` (the runner's 20 Hz log), in the order to visit."""
    poses: Path | None = None
    """run: the ``poses.json`` written by ``plan``."""
    out: Path | None = None
    """plan: where to write ``poses.json`` (default: ``experiments/rl/static_poses/<time>_plan``)."""
    min_step_deg: float = 8.0
    """plan: smallest largest-joint change between neighbouring poses."""
    min_tcp_height_m: float = 0.20
    """plan: lowest TCP above the table (the carton stands in the tray below ~0.18 m)."""
    min_jev_clearance_m: float = 0.30
    """plan: smallest distance of the arm's centre line to the jev camera."""
    joint_speed: float = 0.1
    """run: moveJ speed (rad/s)."""
    settle_s: float = 1.0
    """run: wait after landing before the first frame."""
    shots: int = 3
    """run: frames per camera and pose."""
    shot_gap_s: float = 0.25
    jev_exposure: float = 260.0
    """run: jev exposure with the runs' gain and white balance (as in the runs)."""
    clear_alarms: bool = False
    mw: str = "Thread"


def plan(args: Args) -> Path:
    """Thin the runs' joint logs to poses and check each against the jev camera and the table."""
    height, clearance = tcp_floor_check()
    poses: list[dict] = [{"source": "home", "q": HOME_Q.tolist()}]
    for run in args.runs:
        log = np.load(run / "log.npz")
        last = HOME_Q
        for t, q in zip(log["t"], log["q"], strict=True):
            if np.degrees(np.max(np.abs(q - last))) < args.min_step_deg:
                continue
            if height(q) < args.min_tcp_height_m or clearance(q) < args.min_jev_clearance_m:
                continue
            poses.append({"source": f"{run.name}@{t:.2f}s", "q": np.asarray(q).tolist()})
            last = q
        poses.append({"source": "home", "q": HOME_Q.tolist()})
    for p in poses:
        q = np.asarray(p["q"])
        p["tcp_height_m"] = round(height(q), 4)
        p["jev_clearance_m"] = round(clearance(q), 4)
    out = args.out or experiments_root() / "rl" / "static_poses" / f"{datetime.now():%Y%m%d_%H%M%S}_plan"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "poses.json"
    path.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "poses": poses}, indent=1))
    for i, p in enumerate(poses):
        step = 0.0 if i == 0 else np.degrees(np.max(np.abs(np.subtract(p["q"], poses[i - 1]["q"]))))
        print(f"{i:2d} {p['source']:<34} TCP {1000 * p['tcp_height_m']:4.0f} mm  jev {1000 * p['jev_clearance_m']:4.0f} mm"
              f"  move {step:5.1f} deg")  # fmt: skip
    print(f"{len(poses)} poses -> {path}")
    return path


def record(args: Args) -> bool:
    """moveJ to every pose, stand still, write PNGs and the joint state."""
    import cv2

    from rio.apps.kassow import goto

    if args.poses is None:
        raise SystemExit("--poses is required for run")
    poses = json.loads(args.poses.read_text())["poses"]
    height, clearance = tcp_floor_check()
    for p in poses:  # recheck with the current calibration before anything moves
        q = np.asarray(p["q"])
        if height(q) < 0.15 or clearance(q) < 0.28:
            raise SystemExit(f"pose {p['source']} too close (TCP {height(q):.3f} m, jev {clearance(q):.3f} m)")
    out = experiments_root() / "rl" / "static_poses" / f"{datetime.now():%Y%m%d_%H%M%S}_run"
    out.mkdir(parents=True, exist_ok=True)
    logger.add(out / "run.log", level="INFO")
    calibrations = {cal.role: cal for cal in load_camera_calibrations().values()}
    for role in ROLES:
        (out / "calibration").mkdir(exist_ok=True)
        (out / "calibration" / f"{role}.json").write_text((PACKAGED_CALIBRATION_DIR / f"{role}.json").read_text())
    run_args = RunArgs(command="home", clear_alarms=args.clear_alarms, mw=args.mw, jev_exposure=args.jev_exposure)
    rows: list[dict] = []
    ok = True
    with ExitStack() as stack:
        env = stack.enter_context(live_env(run_args))
        latest = stack.enter_context(cameras(calibrations, run_args, None))
        env.robot.move_gripper(HOME_OPENING, _rt_now() + 0.2)
        for i, p in enumerate(poses):
            state = env.robot.arm.get_state()
            target = {"joint_q": np.asarray(p["q"]), "eef_pose": state["eef_pose"]}
            logger.info("pose {}/{} {}: moveJ", i + 1, len(poses), p["source"])
            status = goto.goto_home(env, target, home_joint_speed=args.joint_speed, set_gripper=False)
            if status is not goto.MoveStatus.LANDED:
                logger.error("pose {}: {}", i, status.name)
                ok = False
                break
            time.sleep(args.settle_s)
            for k in range(args.shots):
                state = env.robot.arm.get_state()
                row = {"pose": i, "shot": k, "source": p["source"], "q_planned": p["q"],
                       "wall_time": time.time(), "joint_q": np.asarray(state["joint_q"]).tolist(),
                       "joint_qd": np.asarray(state["joint_qd"]).tolist(),
                       "flange_pose": np.asarray(state["eef_pose"]).tolist(),
                       "gripper_width_m": gripper_width_m(env, PolicyGripper.from_model(MODEL))}  # fmt: skip
                for key in ("joint_q_sensed", "joint_q_ref"):
                    if key in state:
                        row[key] = np.asarray(state[key]).tolist()
                for role in ROLES:
                    rgb, age = latest(role)
                    name = f"frames/{role}/pose{i:02d}_shot{k}.png"
                    (out / name).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    row[f"{role}_png"] = name
                    row[f"{role}_age_s"] = age
                rows.append(row)
                time.sleep(args.shot_gap_s)
            logger.info("pose {}: saved, q err {:.3f} deg", i, float(np.degrees(np.max(np.abs(
                np.asarray(rows[-1]["joint_q"]) - p["q"])))))  # fmt: skip
    (out / "shots.json").write_text(json.dumps(rows, indent=1))
    (out / "manifest.json").write_text(json.dumps({
        "created": datetime.now().astimezone().isoformat(), "poses_file": str(args.poses), "poses": poses,
        "jev_color": {**JEV_COLOR, "exposure": args.jev_exposure}, "gripper_width_m": width_m(HOME_OPENING),
        "camera_serials": {r: calibrations[r].serial for r in ROLES}, "complete": ok,
    }, indent=1))  # fmt: skip
    print(f"static poses {'done' if ok else 'STOPPED'}: {len(rows)} shots -> {out}", flush=True)
    return ok


def main(args: Args) -> None:
    if args.command == "plan":
        plan(args)
    else:
        raise SystemExit(0 if record(args) else 1)


if __name__ == "__main__":
    main(tyro.cli(Args))
