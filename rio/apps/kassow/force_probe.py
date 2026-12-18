# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Estimate the force at the Kassow flange from joint torques, read-only.

``sample`` connects to KORD, sends no command and only reads joint torques for a
few seconds. ``analyze`` turns the samples into a flange wrench with
``w = pinv(J^T) tau`` and compares a hung mass against ``m * g``.

The arm must be powered and holding position (brakes released). A braked joint
carries the load in the brake and reads no torque.

The test object sits in the closed gripper. Tare with the gripper closed and
empty, so only the object's mass differs. Per pose (jog there with the
pendant, then let go of the arm)::

    uv run python -m rio.apps.kassow.force_probe grip --action close
    uv run python -m rio.apps.kassow.force_probe sample --pose p1 --mass-kg 0
    uv run python -m rio.apps.kassow.force_probe grip --action open
    # hold the object (weighed) between the jaws
    uv run python -m rio.apps.kassow.force_probe grip --action close
    uv run python -m rio.apps.kassow.force_probe sample --pose p1 --mass-kg 1.2
    ...
    uv run python -m rio.apps.kassow.force_probe analyze

``grip`` needs the AG-105 serial port, so no station may be running.

Slow motion while logging (jog with the pendant during the sample)::

    uv run python -m rio.apps.kassow.force_probe sample --pose move1 --mass-kg 0 --duration-s 20 --allow-motion
"""

from __future__ import annotations

import json
import time as pytime
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tyro
from loguru import logger

G = 9.81
NUM_JOINTS = 7
# Joint speed above this (rad/s) makes a static sample invalid.
STATIC_QD = 0.01
# Torque signals compared in ``analyze``. "gravity" ones subtract the URDF model.
SIGNALS = ("tau_dev", "tau_sensed-g", "tau_actual-g")
DEFAULT_OUT = Path("data/force_probe")


@dataclass
class Sample:
    """Read joint torques without commanding the arm."""

    pose: str
    """Name of the arm pose. Samples of one pose are tared against its 0 kg sample."""
    mass_kg: float
    """Mass hung on the gripper (0 for the tare sample)."""
    duration_s: float = 3.0
    rate_hz: float = 100.0
    allow_motion: bool = False
    """Keep a sample in which the arm moved (motion/friction test)."""
    robot_ip: str = "192.168.1.44"
    port: int = 7582
    session_id: int = 1
    out_dir: Path = DEFAULT_OUT


@dataclass
class Sweep:
    """Swing J2 and J4 slowly back and forth with KORD ``moveJ`` while logging torques.

    Moving joints slide instead of sticking, so friction has a known sign. The
    sweep is ``q0 -> q0+d -> q0-d -> q0`` on the chosen joints, repeated.
    """

    pose: str
    mass_kg: float
    joints: tuple[int, ...] = (1, 3)
    """0-based joint indices to move (default J2 and J4)."""
    amplitude_deg: float = 5.0
    speed_deg_s: float = 1.0
    cycles: int = 2
    dry_run: bool = False
    """Print the waypoints and TCP travel without connecting."""
    robot_ip: str = "192.168.1.44"
    port: int = 7582
    session_id: int = 1
    out_dir: Path = DEFAULT_OUT


@dataclass
class Grip:
    """Open or close the AG-105 at a set force and report whether it holds an object."""

    action: str
    """``open`` or ``close``."""
    force: int = 100
    """Grip force in percent (AG-105 accepts 20-100)."""
    port: str = ""
    """Serial device. Empty: ``RIO_GRIPPER_PORT`` / the station default."""


@dataclass
class Analyze:
    """Turn stored samples into flange forces and compare them with ``m * g``."""

    out_dir: Path = DEFAULT_OUT
    ee_frame: str = "end_effector"


def run_sample(args: Sample) -> Path:
    """Record one sample and save it as ``.npz``."""
    import _kord_bridge  # ty: ignore[unresolved-import]

    bridge = _kord_bridge.KordBridge(args.robot_ip, args.port, args.session_id, 80)
    if not bridge.connect():
        raise RuntimeError(f"KORD connect to {args.robot_ip}:{args.port} failed")
    # No command is ever queued, so the RT loop only calls fetchData().
    bridge.start()
    try:
        t0 = pytime.monotonic()
        while bridge.get_state().tick < 5:
            if pytime.monotonic() - t0 > 5.0:
                raise RuntimeError("No KORD sync within 5 s")
            pytime.sleep(0.01)

        rows: dict[str, list] = {k: [] for k in ("q", "qd", "tau", "tau_sensed", "tau_dev", "tau_ref", "tcp", "alarm")}
        n = max(1, int(args.duration_s * args.rate_hz))
        for _ in range(n):
            s = bridge.get_state()
            rows["q"].append(s.joint_q)
            rows["qd"].append(s.joint_qd)
            rows["tau"].append(s.joint_tau)
            rows["tau_sensed"].append(s.joint_tau_sensed)
            rows["tau_dev"].append(s.joint_tau_dev)
            rows["tau_ref"].append(s.joint_tau_ref)
            rows["tcp"].append(s.tcp_pose)
            rows["alarm"].append(s.alarm_code)
            pytime.sleep(1.0 / args.rate_hz)
    finally:
        bridge.stop()

    arrays = {k: np.asarray(v, dtype=np.uint32 if k == "alarm" else np.float64) for k, v in rows.items()}
    qd_max = float(np.abs(arrays["qd"]).max())
    if np.any(arrays["alarm"]):
        logger.warning(f"Alarm active during sample: 0x{int(arrays['alarm'][arrays['alarm'] != 0][0]):08x}")
    if qd_max > STATIC_QD and not args.allow_motion:
        raise RuntimeError(f"Arm moved (max |qd| {qd_max:.3f} rad/s). Hold still or pass --allow-motion.")
    if np.allclose(arrays["tau_sensed"], 0.0) and np.allclose(arrays["tau"], 0.0):
        logger.warning("All torques read 0. Is the arm powered and holding (brakes released)?")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = args.out_dir / f"{args.pose}_{args.mass_kg:g}kg_{stamp}.npz"
    np.savez(
        path,
        meta=np.array(json.dumps({"pose": args.pose, "mass_kg": args.mass_kg, "allow_motion": args.allow_motion})),
        **arrays,  # ty: ignore[invalid-argument-type]  # kwargs unpacking also matches allow_pickle
    )
    np.set_printoptions(precision=2, suppress=True)
    logger.info(f"Saved {path} ({n} rows, max |qd| {qd_max:.4f} rad/s)")
    for key in ("tau", "tau_sensed", "tau_dev", "tau_ref"):
        logger.info(f"  {key:10s} mean {arrays[key].mean(0)}  std {arrays[key].std(0)}")
    return path


def sweep_waypoints(q0: np.ndarray, args: Sweep) -> list[tuple[np.ndarray, float]]:
    """``(q, duration_s)`` per ``moveJ`` of the sweep."""
    d = np.zeros(NUM_JOINTS)
    d[list(args.joints)] = np.radians(args.amplitude_deg)
    t = args.amplitude_deg / args.speed_deg_s
    out: list[tuple[np.ndarray, float]] = []
    for _ in range(args.cycles):
        out += [(q0 + d, t), (q0 - d, 2 * t), (q0.copy(), t)]
    return out


def run_sweep(args: Sweep, q0: np.ndarray | None = None) -> Path | None:
    """Drive the sweep and log every RT tick's torques. Only the E-stop halts a sent ``moveJ``."""
    from rio_hw.robots.kassow_kinematics import KassowKinematics

    kin = KassowKinematics()
    if args.dry_run:
        if q0 is None:
            raise SystemExit("dry run needs q0 from a stored sample")
        p0 = kin.fk(q0)[:3]
        for q, t in sweep_waypoints(q0, args)[:3]:
            dp = kin.fk(q)[:3] - p0
            print(f"q(deg)={np.degrees(q).round(2)}  {t:.1f}s  TCP shift (mm)={(dp * 1000).round(1)}")
        return None

    import _kord_bridge  # ty: ignore[unresolved-import]

    bridge = _kord_bridge.KordBridge(args.robot_ip, args.port, args.session_id, 80)
    if not bridge.connect():
        raise RuntimeError(f"KORD connect to {args.robot_ip}:{args.port} failed")
    bridge.start()
    rows: dict[str, list] = {k: [] for k in ("t", "q", "qd", "tau", "tau_sensed", "tau_dev", "tau_ref", "tcp", "alarm")}

    def log() -> _kord_bridge.State:
        s = bridge.get_state()
        rows["t"].append(pytime.monotonic())
        rows["q"].append(s.joint_q)
        rows["qd"].append(s.joint_qd)
        rows["tau"].append(s.joint_tau)
        rows["tau_sensed"].append(s.joint_tau_sensed)
        rows["tau_dev"].append(s.joint_tau_dev)
        rows["tau_ref"].append(s.joint_tau_ref)
        rows["tcp"].append(s.tcp_pose)
        rows["alarm"].append(s.alarm_code)
        return s

    try:
        t0 = pytime.monotonic()
        while bridge.get_state().tick < 5:
            if pytime.monotonic() - t0 > 5.0:
                raise RuntimeError("No KORD sync within 5 s")
            pytime.sleep(0.01)
        s = bridge.get_state()
        if s.alarm:
            raise RuntimeError(f"Alarm active before the sweep: 0x{s.alarm_code:08x}")
        start_q = np.asarray(s.joint_q)
        if q0 is not None and np.abs(start_q - q0).max() > np.radians(0.5):
            raise RuntimeError(f"Arm is not at the planned start (off by {np.degrees(np.abs(start_q - q0).max()):.2f} deg)")
        for _ in range(100):
            log()
            pytime.sleep(0.01)
        for i, (q, t) in enumerate(sweep_waypoints(start_q, args)):
            cmd = _kord_bridge.MoveJCmd()
            cmd.q = q.tolist()
            cmd.tt_val = t
            cmd.bt_val = 0.0
            bridge.queue_move_j(cmd)
            logger.info(
                f"moveJ {i}: {t:.1f}s to J{[j + 1 for j in args.joints]} = {np.degrees(q[list(args.joints)]).round(2)} deg"
            )
            deadline = pytime.monotonic() + t + 3.0
            moved = False
            while True:
                s = log()
                pytime.sleep(0.01)
                if s.alarm:
                    raise RuntimeError(f"Alarm during sweep: 0x{s.alarm_code:08x}")
                err = np.abs(np.asarray(s.joint_q) - q).max()
                moving = np.abs(np.asarray(s.joint_qd)).max() > 1e-3
                moved |= moving
                if moved and not moving and err < 2e-3:
                    break
                if pytime.monotonic() > deadline:
                    raise RuntimeError(f"moveJ {i} did not arrive (error {np.degrees(err):.2f} deg)")
        for _ in range(100):
            log()
            pytime.sleep(0.01)
    finally:
        bridge.stop()
        if rows["t"]:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = args.out_dir / f"sweep_{args.pose}_{args.mass_kg:g}kg_{stamp}.npz"
            arrays = {k: np.asarray(v, dtype=np.uint32 if k == "alarm" else np.float64) for k, v in rows.items()}
            meta = {
                "pose": args.pose,
                "mass_kg": args.mass_kg,
                "allow_motion": True,
                "sweep": True,
                "joints": list(args.joints),
            }
            np.savez(path, meta=np.array(json.dumps(meta)), **arrays)  # ty: ignore[invalid-argument-type]
            logger.info(f"Saved {path} ({len(rows['t'])} rows)")
    return path


# AG-105 register 0x0201 (grip state) values.
GRIP_STATES = {0: "moving", 1: "reached target, no object", 2: "object caught", 3: "object dropped"}


def run_grip(args: Grip) -> None:
    """Set the AG-105 force, move to fully open or closed, then print the grip state."""
    from rio_hw.robots.utils.ag_driver import AgGripperDriver

    from rio.apps.kassow.hardware import GRIPPER_PORT

    if args.action not in ("open", "close"):
        raise SystemExit("--action must be open or close")
    drv = AgGripperDriver(connection_type="SERIAL", robot_port=args.port or GRIPPER_PORT, timeout=0.1)
    drv.connect()
    try:
        drv.set_force(args.force)
        drv.set_position(1000 if args.action == "open" else 0)
        t0 = pytime.monotonic()
        state = 0
        while pytime.monotonic() - t0 < 5.0:
            pytime.sleep(0.2)
            state = drv._read_register_blocking(0x0201)
            if state != 0:
                break
        pos = drv.read_position()
    finally:
        drv.close_conn()
    logger.info(f"Gripper {args.action} at {args.force}% force: opening {pos} permille, {GRIP_STATES.get(state, state)}")


def flange_wrench(kin, q: np.ndarray, tau: np.ndarray, ee_frame_id: int) -> tuple[np.ndarray, float]:
    """Least-squares flange wrench ``[F, M]`` (base axes) for each torque row.

    Args:
        kin: ``KassowKinematics`` (Pinocchio model/data).
        q: Joint positions, ``(N, 7)``.
        tau: Joint torques, ``(N, 7)``.
        ee_frame_id: Pinocchio frame id of the flange.

    Returns:
        Wrenches ``(N, 6)`` and the smallest singular value of ``J`` at the mean pose.
    """
    import pinocchio as pin  # ty: ignore[unresolved-import]

    out = np.empty((len(q), 6))
    for i, (qi, ti) in enumerate(zip(q, tau, strict=True)):
        J = pin.computeFrameJacobian(kin.model, kin.data, qi, ee_frame_id, pin.LOCAL_WORLD_ALIGNED)
        out[i] = np.linalg.lstsq(J.T, ti, rcond=None)[0]
    J = pin.computeFrameJacobian(kin.model, kin.data, q.mean(0), ee_frame_id, pin.LOCAL_WORLD_ALIGNED)
    return out, float(np.linalg.svd(J, compute_uv=False)[-1])


def gravity(kin, q: np.ndarray) -> np.ndarray:
    """URDF gravity torque per row (arm only, no gripper or payload)."""
    import pinocchio as pin  # ty: ignore[unresolved-import]

    return np.array([pin.computeGeneralizedGravity(kin.model, kin.data, qi) for qi in q])


def run_analyze(args: Analyze) -> None:
    """Print tared and absolute flange forces for every sample in ``out_dir``."""
    from rio_hw.robots.kassow_kinematics import KassowKinematics

    kin = KassowKinematics(ee_frame=args.ee_frame)
    files = sorted(f for f in args.out_dir.glob("*.npz") if not f.name.startswith("sweep_"))
    if not files:
        raise SystemExit(f"No samples in {args.out_dir}")

    results: list[dict] = []
    for f in files:
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        q = d["q"]
        g = gravity(kin, q)
        signals = {
            "tau_dev": d["tau_dev"],
            "tau_sensed-g": d["tau_sensed"] - g,
            "tau_actual-g": d["tau"] - g,
        }
        res = {**meta, "file": f.name, "qd_max": float(np.abs(d["qd"]).max())}
        for name, tau in signals.items():
            w, smin = flange_wrench(kin, q, tau, kin.ee_id)
            res[name] = {"F": w[:, :3].mean(0), "F_std": w[:, :3].std(0), "M": w[:, 3:].mean(0)}
            res["sigma_min"] = smin
        # Model check: does the URDF gravity match what the arm senses?
        res["model_resid_Nm"] = np.abs((d["tau_sensed"] - g).mean(0))
        results.append(res)

    np.set_printoptions(precision=2, suppress=True)
    print("\nPer sample (flange force in base axes, N; std = noise over the sample)")
    for r in results:
        print(
            f"\n{r['file']}  pose={r['pose']} m={r['mass_kg']} kg  max|qd|={r['qd_max']:.3f}  sigma_min(J)={r['sigma_min']:.3f}"
        )
        for name in SIGNALS:
            s = r[name]
            print(f"  {name:13s} F={s['F']}  std={s['F_std']}  M={s['M']}")
        print(f"  |tau_sensed - g_urdf| per joint: {r['model_resid_Nm']}")

    print("\nTared against the 0 kg sample of the same pose. Expected dF = [0, 0, -m g].")
    print("scale = dF . F_exp / |F_exp|^2 (1.0 = right units and sign), err = |dF - F_exp| in N")
    summary: dict[str, list[float]] = {s: [] for s in SIGNALS}
    by_pose: dict[str, list[dict]] = {}
    for r in results:
        if not r["allow_motion"]:
            by_pose.setdefault(r["pose"], []).append(r)
    for pose, rs in by_pose.items():
        tares = [r for r in rs if r["mass_kg"] == 0]
        if not tares:
            print(f"  {pose}: no 0 kg sample, skipped")
            continue
        tare = tares[-1]
        for r in rs:
            if r["mass_kg"] == 0:
                continue
            f_exp = np.array([0.0, 0.0, -r["mass_kg"] * G])
            line = f"  {pose} {r['mass_kg']:g} kg:"
            for name in SIGNALS:
                dF = r[name]["F"] - tare[name]["F"]
                scale = float(dF @ f_exp / (f_exp @ f_exp))
                err = float(np.linalg.norm(dF - f_exp))
                summary[name].append(err)
                line += f"  {name} dF={dF} scale={scale:.2f} err={err:.1f}"
            print(line)

    print("\nMean tared error over all poses and masses (N):")
    for name, errs in summary.items():
        if errs:
            print(f"  {name:13s} mean {np.mean(errs):.1f}  max {np.max(errs):.1f}  (n={len(errs)})")


def main() -> None:
    """CLI entry: ``sample``, ``grip`` or ``analyze``."""
    args = tyro.extras.subcommand_cli_from_dict({"sample": Sample, "sweep": Sweep, "grip": Grip, "analyze": Analyze})
    if isinstance(args, Sample):
        run_sample(args)
    elif isinstance(args, Sweep):
        run_sweep(args)
    elif isinstance(args, Grip):
        run_grip(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
