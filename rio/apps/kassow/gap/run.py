# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Roll out the GaP package's ``insert_v2`` graph on the real Kassow cell.

The package (``kassow_gap_policy``, 5th version of 2026-11-25, twin folder ``kassow_sort_steckinlay``)
lives in ``policies/kassow_gap_policy_v5`` (unchanged; v4 next to it); ``--package`` or
``$RIO_GAP_TWIN`` points elsewhere. Its graph and
scripts run unchanged; this module provides the ``robot.*`` tools (``cell.py``) and
the twin geometry (``twin.py``).

Three steps, each safe to repeat::

    # 1. No hardware: package, calibrations, kinematics, and the whole motion plan from the priors.
    uv run python -m rio.apps.kassow.gap check
    # 1b. Check the jev camera against the twin's view (the 2026-11-25 twin adds no extra turn).
    uv run python -m rio.apps.kassow.gap aim
    # 2. Fixed cameras only, no arm: SAM 3.1 on the overview and jev images, then the plan from them.
    uv run python -m rio.apps.kassow.gap look
    # 3. The graph. --dry-run: virtual arm, real cameras. Without it, every motion waits for approval.
    uv run python -m rio.apps.kassow.gap run --dry-run
    uv run python -m rio.apps.kassow.gap run

Answer motion prompts on stdin (Enter or ``y`` runs, ``q`` stops). Logs, camera frames and
the perception debug images go to ``experiments/gap/<time>/``.

Needs ``mujoco`` and ``meta-sam-parser`` in the environment (``uv pip install mujoco meta-sam-parser``),
and the SAM 3.1 key in ``$MODEL_API_KEY``, ``~/.config/sam3/api_key`` or ``~/.config/rio/sam.env``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Generator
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

from .cell import (
    CAMERA_CLEARANCE_M,
    FLOOR_CLEARANCE_M,
    CellTools,
    DryArm,
    Guard,
    Operator,
    corrected_kin_class,
    pose_text,
    world_point,
)
from .record import ProprioRecorder, write_manifest
from .twin import (
    Frames,
    changed_sources,
    check_tcp_offset,
    kassow_task_module,
    package_dir,
    scene_data,
    se3,
)
from .workflow import Result, Runner, install_shims

MINIMAL_FLOOR_CLEARANCE_M = 0.02
"""``--guard minimal``: the TCP's floor above the table, as in the package's ``real/connector.py``."""
ROLES = ("wrist", "overview", "jev")
CAMERA_ADDRS = {"wrist": "127.0.0.1:5150", "overview": "127.0.0.1:5151", "jev": "127.0.0.1:5152"}
CAMERA_FPS = {"wrist": 15, "overview": 15, "jev": 6}  # jev is on USB 2 (``experiments.jev_camera``)
JEV_COLOR = {"exposure": 166.0, "gain": 64.0, "white_balance": 4600.0}
"""Fixed colour settings of the jev camera: the values its auto exposure and white balance report once settled,
held. With them on, auto exposure brightened the image within ~2 s and auto white balance cooled it, and the
policy's wall-edge contrast (red over blue, threshold 15) fell from 27 to 9; held, it stays >= 23 (2026-11-25)."""
DEMO_START_OPENING = 0.66
"""The twin's home gripper (``home_gripper_q=.32`` of 0.93), as an opening."""


@dataclass
class Args:
    """GaP graph rollout on the Kassow cell."""

    command: tyro.conf.Positional[Literal["check", "aim", "look", "run", "retract"]] = "check"
    """check: offline plan. aim: turn the jev camera to the twin's view. look: fixed cameras + SAM, no arm.
    run: the graph."""
    clear_alarms: bool = False
    """Clear recoverable KORD alarms when the arm connects (after a protective stop the operator has checked)."""
    retract_m: float = 0.06
    """retract: how far to pull the TCP back along its tool axis (out of a grasp it got stuck in)."""
    jev_tilt_deg: float = 0.0
    """aim: the twin's turn of the jev camera about its optical x axis (``KASSOW_JEV_TILT_DEG``)."""
    no_window: bool = False
    """aim: only print and write ``aim.png``, no window."""
    package: Path | None = None
    """The package's twin folder (``kassow_sort_steckinlay``); default ``$RIO_GAP_TWIN`` or the repo copy in ``policies/``."""
    graph: str = "insert_v2"
    """Graph folder under ``gap/graphs``. ``insert_v1`` needs simulator tools and does not run here."""
    dry_run: bool = False
    """run: virtual arm on the package's kinematics, real overview and jev cameras, approvals automatic."""
    start: bool = True
    start_node: str | None = None
    """run: begin at this top-level node instead of START, e.g. ``insert`` while the carton is still held."""
    """run: moveJ to the demonstration's start joints first (as the twin does), with approval."""
    speed_scale: float = 0.5
    """run: play the graph's lines this much slower than planned (1.0: as in the twin, 0.1 m/s)."""
    home_joint_speed: float = 0.15
    """Fastest joint speed of the start moveJ, rad/s."""
    guard: Literal["rio", "minimal"] = "rio"
    """Path checks before every motion. ``rio``: start gap, joint limits and speed, 30 mm floor, jev camera
    keep-out, 15 mm finger clearance to the tray, per-path joint travel. ``minimal``: only what the policy's own
    real-robot connector checks (start gap, joint limits, speed, TCP 20 mm above the table); joint speed stays at
    the cell's servo limit of 0.6 rad/s."""
    camera_clearance_m: float = CAMERA_CLEARANCE_M
    """Keep-out radius from the jev camera to the arm's centre line (contact was at 0.19 m on 2026-11-16)."""
    jev_auto_color: bool = False
    """Leave the jev camera's auto exposure and white balance on instead of holding ``JEV_COLOR``."""
    stop_after: str | None = None
    """run: stop once this node has finished, e.g. ``grasp/refine`` (the arm stays at the pregrasp)."""
    record_video: bool = True
    """run: record all started cameras to ``video/<role>.mp4`` (with per-frame timestamps) and the arm and gripper
    to ``proprio.npz`` in the log folder."""
    proprio_hz: float = 50.0
    """run: sampling rate of ``proprio.npz``."""
    note: str = ""
    """run: the operator's description of the start state (placement, stopper distance, measured tilt, ...);
    stored in ``manifest.json``."""
    adapt: bool = False
    """Real-cell adaptation of the 2026-11-24 perception (``adapt.py``): carton by text prompt, walls by
    multi-height prompts, higher grasp. Off: the package's policy runs unchanged (built in sim, applied here)."""
    mw: str = "Thread"


@dataclass
class Setup:
    """Everything a command needs that does not touch hardware."""

    folder: Path
    graph_dir: Path
    frames: Frames
    calibrations: dict[str, CameraCalibration]
    overrides: dict[str, Any]
    kin: Any
    start_q: np.ndarray
    guard: Guard
    log_dir: Path


def setup(args: Args) -> Setup:
    """Find the package, install the script shims, load kinematics and calibrations, open a log folder."""
    folder = package_dir(args.package)
    changed = changed_sources(folder)
    if changed:
        logger.warning("package files differ from the version twin.py was written for: {}", changed)
    graph_dir = folder / "gap" / "graphs" / args.graph
    if not (graph_dir / "workflow.json").exists():
        raise SystemExit(f"no graph {graph_dir}")
    log_dir = experiments_root() / "gap" / f"{datetime.now():%Y%m%d_%H%M%S}_{args.command}"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KASSOW_TWIN"] = str(folder)
    os.environ["KASSOW_PERCEPTION_DIR"] = str(log_dir / "perception")
    _sam_key()
    scene = scene_data(folder)
    install_shims(kassow_task_module(folder))
    sys.path.insert(0, str(folder / "gap"))  # calib, vision, sam31, as perception.py does
    sys.path.insert(0, str(graph_dir / "scripts"))  # the scripts do the same; one shared ``kin`` module
    overrides: dict[str, Any] = {}
    if args.adapt:
        import perception  # ty: ignore[unresolved-import]  # the package's, from the scripts folder

        from . import adapt

        del perception
        adapt.install()
        overrides = adapt.overrides()
    kin_module = load_script_module(graph_dir / "scripts" / "kin.py", "kin")
    package_gripper = Frames.from_scene(scene).gripper
    try:
        tcp_offset = check_tcp_offset(float(kin_module.TCP_OFFSET[2]), package_gripper)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    logger.info("package gripper {} (AG95 widths: {}), TCP {:.4f} m", package_gripper.model, package_gripper.legacy_ag95,
                tcp_offset)  # fmt: skip
    kin_module.Kassow = corrected_kin_class(kin_module.Kassow)  # before the first kassow(): it is cached
    kin = kin_module.kassow()
    frames = Frames.from_scene(scene, tcp_offset)
    calibrations = _calibrations(scene)
    start_q = _demo_start(folder)
    keep_out = [(world_point(frames, calibrations["jev"]), args.camera_clearance_m)]
    import calib  # ty: ignore[unresolved-import]  # the package's; its tray walls are already in the world frame

    obstacles = [(np.asarray(xf[:3], dtype=float), np.asarray(half, dtype=float)) for xf, half in calib.tray_walls()]
    if args.guard == "rio":
        guard = Guard(kin, keep_out, floor_z=frames.table_height_m + FLOOR_CLEARANCE_M, obstacles=obstacles)
    else:  # the package's own real-robot checks (real/connector.py): start gap, joint limits, speed, 20 mm floor
        guard = Guard(
            kin,
            [],
            floor_z=frames.table_height_m + MINIMAL_FLOOR_CLEARANCE_M,
            max_travel=np.full(7, np.inf),
        )
        logger.warning("guard minimal: no jev keep-out, no finger clearance, no per-path travel limit")
    logger.add(log_dir / "run.log", level="INFO")
    logger.info("package {} graph {} log {}", folder, args.graph, log_dir)
    return Setup(folder, graph_dir, frames, calibrations, overrides, kin, start_q, guard, log_dir)


def load_script_module(path: Path, name: str):
    """Import a package module by file and register it under ``name``."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sam_key() -> None:
    """Expose the rio SAM key (``~/.config/rio/sam.env``) as ``MODEL_API_KEY`` for ``gap/sam31.py``."""
    if os.environ.get("MODEL_API_KEY") or (Path.home() / ".config" / "sam3" / "api_key").exists():
        return
    env = Path.home() / ".config" / "rio" / "sam.env"
    if not env.exists():
        logger.warning("no SAM 3.1 key found; look and run will fail at the first SAM call")
        return
    for line in env.read_text().splitlines():
        key, _, value = line.removeprefix("export ").partition("=")
        if key.strip() == "SAM_API_KEY" and value.strip():
            os.environ["MODEL_API_KEY"] = value.strip().strip("'\"")
            return


def _calibrations(scene: dict) -> dict[str, CameraCalibration]:
    """rio's packaged calibration per role; warns when the package's twin was built from other cameras."""
    by_role = {cal.role: cal for cal in load_camera_calibrations().values()}
    missing = [role for role in ROLES if role not in by_role]
    if missing:
        raise SystemExit(f"no rio calibration for {missing}")
    for role in ROLES:
        twin_serial = str(scene["cameras"][role]["serial"])
        if twin_serial != by_role[role].serial:
            logger.warning("{}: twin camera {} but rio calibrates {}", role, twin_serial, by_role[role].serial)
    return {role: by_role[role] for role in ROLES}


def _demo_start(folder: Path) -> np.ndarray:
    """First joints of the demonstration the twin starts from (``ref/demo/sort_traj_0000``)."""
    traj = np.genfromtxt(folder / "ref/demo/sort_traj_0000/trajectory.csv", delimiter=",", names=True)
    return np.array([traj[f"q{i}_rad"][0] for i in range(7)], dtype=float)


# --- logging -----------------------------------------------------------------


def brief(value: Any, depth: int = 0) -> Any:
    """``value`` with images and long paths shortened, for the log."""
    if isinstance(value, np.ndarray):
        return f"<array {value.shape}>" if value.size > 16 else np.round(value, 4).tolist()
    if isinstance(value, dict):
        if "rgb" in value:
            return {k: brief(v, depth + 1) for k, v in value.items() if k != "rgb"} | {"rgb": "<image>"}
        return {k: brief(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        if len(value) > 12:
            return f"<{len(value)} items>"
        return [brief(v, depth + 1) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def event_logger(log_dir: Path) -> Callable[[dict], None]:
    """Write events to ``events.jsonl`` and the important ones to the terminal."""
    path = log_dir / "events.jsonl"

    def emit(event: dict) -> None:
        event = brief(event)
        with path.open("a") as handle:
            handle.write(json.dumps(event, default=str) + "\n")
        kind, node = event["event"], event["node"]
        if kind in ("script_start", "subgraph_start"):
            print(f"[{node}] {event.get('name', '')}", flush=True)
        elif kind == "script_end":
            print(f"[{node}] -> {json.dumps(event.get('outputs'), default=str)[:300]}", flush=True)
        elif kind in ("script_error", "tool_error", "subgraph_error"):
            print(f"[{node}] ERROR {event.get('error')}", flush=True)
        elif kind in ("route", "subgraph_end", "end", "run_end"):
            print(f"[{node}] {kind} {json.dumps({k: v for k, v in event.items() if k not in ('t', 'event', 'node')})}")

    return emit


# --- cameras ------------------------------------------------------------------


@contextmanager
def cameras(
    roles: tuple[str, ...],
    calibrations: dict[str, CameraCalibration],
    mw: str,
    jev_color: dict | None = JEV_COLOR,
    video_dir: Path | None = None,
) -> Generator:
    """Start the RealSense nodes of ``roles``; yield ``photo(role)`` (fresh RGB, or None for a role not started).

    ``jev_color`` holds the jev camera's exposure, gain and white balance; None leaves them automatic.
    ``video_dir`` records every started camera to ``<role>.mp4`` there while the block runs.
    """
    from rio_hw import time
    from rio_hw.middleware import ServerManager

    from rio.apps.kassow.jev_ask import CAMERA_WARMUP_S, fresh_frame
    from rio.cfg import Camera
    from rio.envs.factory import make_cameras

    specs = {
        role: Camera(
            addr=CAMERA_ADDRS[role],
            cam_type="Realsense",
            serial=calibrations[role].serial,
            model="D400",
            enable_depth=False,
            hardware_reset=False,
            freq=CAMERA_FPS[role],
            resolution=(calibrations[role].height, calibrations[role].width),
            resolution_depth=(calibrations[role].height, calibrations[role].width),
        )
        for role in roles
    }
    servers, clients = make_cameras(mw, specs)
    with ExitStack() as stack:
        stack.enter_context(ServerManager(mw, list(servers.values())))
        live = {role: stack.enter_context(clients[role]()) for role in roles}
        if jev_color is not None and "jev" in live:
            live["jev"].set_exposure(jev_color["exposure"], jev_color["gain"])
            live["jev"].set_white_balance(jev_color["white_balance"])
            logger.info("jev camera colour held: {}", jev_color)
        for cam in live.values():
            fresh_frame(cam, max_age_s=1.0)
        time.sleep(CAMERA_WARMUP_S)  # auto exposure settles after the first frames (jev_ask does the same)
        for role in live:
            logger.info("{} camera {} ready", role, calibrations[role].serial)
        if video_dir is not None:
            from rio.data.video_record import CameraVideoRecorder

            for role, cam in live.items():
                stack.enter_context(CameraVideoRecorder(cam, video_dir / f"{role}.mp4", fps=CAMERA_FPS[role]))

        def photo(role: str) -> np.ndarray | None:
            if role not in live:
                return None
            return np.asarray(fresh_frame(live[role], max_age_s=0.5))[..., :3].astype(np.uint8)

        try:
            yield photo
        finally:
            if jev_color is not None and "jev" in live:
                # The camera keeps its options while powered: give the other experiments their auto modes back.
                live["jev"].set_exposure()
                live["jev"].set_white_balance()
                time.sleep(1.0)  # the node applies queued options in its loop, before the server stops
                logger.info("jev camera colour back to auto")


def blank_wrist(photo: Callable[[str], np.ndarray | None]) -> Callable[[str], np.ndarray | None]:
    """``photo`` with a black wrist image: the virtual arm is not where the real wrist camera is."""

    def wrapped(role: str) -> np.ndarray | None:
        if role == "wrist":
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return photo(role)

    return wrapped


# --- commands -----------------------------------------------------------------


def plan_from_priors(runner: Runner) -> tuple[dict, dict]:
    """The grasp and insert plans from the start pose and the insert's design walls (no camera)."""
    import calib  # ty: ignore[unresolved-import]  # the package's, importable once the shims are in
    import vision  # ty: ignore[unresolved-import]
    from scipy.spatial.transform import Rotation

    carton = np.asarray(calib.carton_prior(), dtype=float)
    carton_pose = np.eye(4)
    carton_pose[:3, :3] = Rotation.from_quat(carton[3:7]).as_matrix()
    carton_pose[:3, 3] = carton[:3]
    walls = [vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip) for strip in (0, 1)]
    gp, gr = vision.slot_goal(walls, calib.CRATE_P, calib.CRATE_R)
    goal = np.eye(4)
    goal[:3, :3] = gr.as_matrix()
    goal[:3, 3] = gp
    n = calib.CRATE_NORMAL
    slot = {"goal": se3(goal), "normal": {"x": n[0], "y": n[1], "z": n[2]}}
    grasp = runner.run_node("grasp/plan", {"carton": se3(carton_pose)})
    insert = runner.run_node("insert/plan", {"slot": slot})
    return grasp, insert


MOTIONS = (
    ("grasp/approach", "grasp", "pregrasp", {}),
    ("grasp/above", "grasp", "above", {}),
    ("grasp/reach", "grasp", "grasp", {"speed_mps": 0.04}),
    ("grasp/pull", "grasp", "pulled", {}),
    ("grasp/lift", "grasp", "clear", {}),
    ("insert/over", "insert", "over", {}),
    ("insert/down", "insert", "inserted", {"speed_mps": 0.05}),
    ("insert/away", "insert", "retreat", {}),
)
"""The graph's line moves in order: node, plan, plan field, extra inputs."""


def walk_plan(runner: Runner, grasp: dict, insert: dict) -> bool:
    """Run every line move of the plan on a virtual arm from the start joints; print each target and check."""
    plans = {"grasp": grasp, "insert": insert}
    ok = True
    for node, plan, key, extra in MOTIONS:
        target = plans[plan][key]
        try:
            out = runner.run_node(node, {"target": target, **extra})
            print(f"  {node:16s} {pose_text(target)}  -> {out}", flush=True)
        except Exception as error:
            ok = False
            print(f"  {node:16s} {pose_text(target)}  FAILED {error}", flush=True)
            break
    return ok


def command_check(args: Args) -> bool:
    """Offline: frames, calibrations, kinematics and the planned motions from the priors."""
    s = setup(args)
    from rio_hw.robots.kassow_kinematics import KassowKinematics

    q0 = s.start_q
    s.kin.tcp(q0)
    flange_mjcf = s.kin.data.xpos[s.kin.flange].copy()
    urdf = KassowKinematics()
    flange_urdf = np.asarray(urdf.fk(q0), dtype=float)[:3]
    print(f"start joints (demo) deg: {np.degrees(q0).round(1).tolist()}")
    print(f"flange in base at start, twin MJCF vs rio URDF: {1000 * np.linalg.norm(flange_mjcf - flange_urdf):.1f} mm")
    scene = scene_data(s.folder)
    for role in ("overview", "jev"):
        cal = s.calibrations[role]
        twin_pose = np.asarray(scene["cameras"][role]["pose_base"][:3])
        assert cal.base_from_camera is not None
        print(
            f"{role}: rio calibration {cal.serial} fitted {cal.fitted}, "
            f"{1000 * np.linalg.norm(cal.base_from_camera[:3, 3] - twin_pose):.1f} mm from the twin's camera"
        )
    print(f"jev keep-out centre (world): {np.round(s.guard.keep_out[0][0], 3).tolist()} r={s.guard.keep_out[0][1]} m")
    arm = DryArm(s.kin, q0, DEMO_START_OPENING, s.frames.tcp_offset_m)
    tools = CellTools(arm, lambda role: None, s.calibrations, s.frames, s.guard, Operator(auto=True))
    runner = Runner(s.graph_dir, tools, on_event=event_logger(s.log_dir), overrides=s.overrides)
    grasp, insert = plan_from_priors(runner)
    print("motion plan from the priors (23 deg carton, design walls), virtual arm:")
    ok = walk_plan(runner, grasp, insert)
    print("check ok" if ok else "check FAILED", f"(log {s.log_dir})")
    return ok


def command_aim(args: Args) -> bool:
    """Live jev view with the twin's target view over it, until ``q`` in the window or Ctrl-C."""
    from .aim import aim

    s = setup(args)  # puts the package's calib and vision on the path
    import calib  # ty: ignore[unresolved-import]
    import vision  # ty: ignore[unresolved-import]

    outlines = []
    for strip in (0, 1):
        hinge, rot = vision.wall_pose(calib.CRATE_P, calib.CRATE_R, strip)
        outlines.append((f"Wand {strip}", vision.box_corners(vision.panel_xform(hinge, rot), vision.PANEL_HALF)))
    outlines.append(("Schachtel", vision.box_corners(calib.carton_prior(), vision.CARTON_HALF)))
    wrist = json.loads((Path(__file__).resolve().parents[1] / "calibration" / "wrist.json").read_text())
    with cameras(("jev",), s.calibrations, args.mw) as photo:
        try:
            aim(
                lambda: photo("jev"),
                s.calibrations["jev"],
                s.frames.world_from_base,
                outlines,
                args.jev_tilt_deg,
                np.asarray(wrist["base_from_marker"], dtype=float),
                s.log_dir,
                show=not args.no_window,
            )
        except KeyboardInterrupt:
            pass
    print(f"last view: {s.log_dir / 'aim.png'}")
    return True


def command_retract(args: Args) -> bool:
    """Pull the TCP straight back along its own tool axis by ``retract_m``, slowly, after a check and approval."""
    from .cell import LiveArm
    from .twin import from_se3
    from .workflow import NodeContext, load_script

    s = setup(args)
    operator = Operator()
    move_line = load_script(s.graph_dir / "scripts" / "move_line.py")
    with live_env(args) as env:
        tools = CellTools(LiveArm(env, s.frames), lambda role: None, s.calibrations, s.frames, s.guard, operator, 1.0)
        tools.forward_kinematics([])
        tcp = from_se3(tools.get_ee_pose()["pose"])
        target = tcp.copy()
        target[:3, 3] = tcp[:3, 3] - args.retract_m * tcp[:3, :3] @ [0.0, 0.0, 1.0]
        logger.info(
            "retract {:.0f} mm along -tool z: {} -> {}",
            1000 * args.retract_m,
            np.round(tcp[:3, 3], 3).tolist(),
            np.round(target[:3, 3], 3).tolist(),
        )
        out = move_line(NodeContext(tools, "retract"), target=se3(target), speed_mps=0.02)
    print(f"retract: {out}")
    return bool(out.get("reached"))


def command_look(args: Args) -> bool:
    """Fixed cameras and SAM 3.1, no arm: the carton from the overview, bay 1 from the jev camera, then the plan."""
    s = setup(args)
    arm = DryArm(s.kin, s.start_q, DEMO_START_OPENING, s.frames.tcp_offset_m)
    with cameras(("overview", "jev"), s.calibrations, args.mw, None if args.jev_auto_color else JEV_COLOR) as photo:
        tools = CellTools(arm, photo, s.calibrations, s.frames, s.guard, Operator(auto=True))
        from .cell import save_frames

        save_frames(s.log_dir / "frames", tools.get_observation())
        runner = Runner(s.graph_dir, tools, on_event=event_logger(s.log_dir), overrides=s.overrides)
        look = runner.run_node("grasp/look")
        print(f"carton: tilt {look['tilt_deg']} deg, IoU {look['iou']:.2f}, SAM {look['score']:.2f}")
        slot = runner.run_node("insert/slot", {"space": 1})
        print(f"bay 1 walls: {slot['walls']}")
    grasp = runner.run_node("grasp/plan", {"carton": look["carton"]})
    insert = runner.run_node("insert/plan", {"slot": slot})
    print("motion plan from the cameras, virtual arm from the start joints:")
    ok = walk_plan(runner, grasp, insert)
    print("look ok" if ok else "look FAILED", f"(images in {s.log_dir / 'perception'})")
    return ok


def command_run(args: Args) -> Result:
    """The whole graph, on the virtual arm (``--dry-run``) or the real one."""
    s = setup(args)
    write_manifest(
        s.log_dir,
        args,
        s.folder,
        {
            "tcp_offset_m": s.frames.tcp_offset_m,
            "gripper": s.frames.gripper.describe(),
            "camera_fps": CAMERA_FPS,
            "jev_color": None if args.jev_auto_color else JEV_COLOR,
            "start_joints_rad": s.start_q,
            "world_from_base": s.frames.world_from_base,
            "table_height_m": s.frames.table_height_m,
            "camera_clearance_m": args.camera_clearance_m,
            "guard": args.guard,
        },
    )
    operator = Operator(auto=args.dry_run)
    with ExitStack() as stack:
        if args.dry_run:
            arm = DryArm(s.kin, s.start_q, DEMO_START_OPENING, s.frames.tcp_offset_m)
            photo = blank_wrist(
                stack.enter_context(
                    cameras(("overview", "jev"), s.calibrations, args.mw, None if args.jev_auto_color else JEV_COLOR)
                )
            )
        else:
            env = stack.enter_context(live_env(args))
            from .cell import LiveArm

            arm = LiveArm(env, s.frames)
            if args.record_video:
                stack.enter_context(ProprioRecorder(env, s.log_dir / "proprio.npz", hz=args.proprio_hz))
            photo = stack.enter_context(
                cameras(
                    ROLES,
                    s.calibrations,
                    args.mw,
                    None if args.jev_auto_color else JEV_COLOR,
                    s.log_dir / "video" if args.record_video else None,
                )
            )
            if args.start and not move_to_start(env, s, operator, args.home_joint_speed):
                return Result("stopped", reason="start pose not reached")
        tools = CellTools(
            arm, photo, s.calibrations, s.frames, s.guard, operator, args.speed_scale, frames_dir=s.log_dir / "frames"
        )
        log_event = event_logger(s.log_dir)
        finished: set[str] = set()

        def on_event(event: dict) -> None:
            if event.get("event") in ("script_end", "subgraph_end"):
                finished.add(str(event.get("node")))
            log_event(event)

        def should_stop() -> bool:
            return operator.stopped() or (args.stop_after is not None and args.stop_after in finished)

        runner = Runner(s.graph_dir, tools, on_event=on_event, should_stop=should_stop, overrides=s.overrides)
        started = time.time()
        result = runner.run(args.start_node)
        (s.log_dir / "result.json").write_text(
            json.dumps(
                {"status": result.status, "end": result.end, "reason": result.reason, "duration_s": time.time() - started}
            )
        )
    mode = "dry run " if args.dry_run else ""
    print(f"{mode}{result.status}: {result.reason} (log {s.log_dir})", flush=True)
    return result


@contextmanager
def live_env(args: Args) -> Generator:
    """Arm (``joint_vel`` controller) and gripper, no cameras, no keyboard, no recorder."""
    from rio_hw.middleware import ServerManager

    from rio.apps.kassow.orchestrator.actions import Args as OrchestratorArgs
    from rio.apps.kassow.orchestrator.actions import station_cfg
    from rio.apps.kassow.policy_cfgs.pi05_lerobot_joint import JOINT_MAX_ACCEL
    from rio.envs.env import make_env

    station = station_cfg(OrchestratorArgs(mw=args.mw))
    station.cameras = {}
    station.teleop_keyboard = None
    station.recorder = None
    station.arm_cfg.robot_controller = "joint_vel"
    station.arm_cfg.max_joint_accel = JOINT_MAX_ACCEL
    station.arm_cfg.clear_alarms_on_start = args.clear_alarms
    servers, _, env = make_env(station)
    with ServerManager(args.mw, list(servers.values())), env:
        yield env


def move_to_start(env, s: Setup, operator: Operator, home_joint_speed: float) -> bool:
    """moveJ to the demonstration's start joints, after a keep-out check and approval."""
    from rio.apps.kassow import goto

    state = env.robot.arm.get_state()
    q = np.asarray(state["joint_q"], dtype=float)
    path = np.linspace(q, s.start_q, 50)
    problems = [p for p in s.guard.problems(path, q, 1.0) if "rad/s" not in p and "starts" not in p]
    if problems:
        logger.error("start moveJ refused: {}", "; ".join(problems))
        return False
    turn = np.degrees(np.abs(s.start_q - q))
    text = (
        f"moveJ to the demo start joints {np.degrees(s.start_q).round(1).tolist()} deg, "
        f"largest change {turn.max():.1f} deg (J{int(turn.argmax()) + 1}), gripper opening {DEMO_START_OPENING}"
    )
    if not operator.confirm(text):
        return False
    home = {"joint_q": s.start_q, "eef_pose": state["eef_pose"], "gripper": DEMO_START_OPENING}
    status = goto.goto_home(env, home, home_joint_speed=home_joint_speed)
    logger.info("start moveJ: {}", status.name)
    return status is goto.MoveStatus.LANDED


def main(args: Args) -> None:
    if args.command == "check":
        ok = command_check(args)
    elif args.command == "aim":
        ok = command_aim(args)
    elif args.command == "retract":
        ok = command_retract(args)
    elif args.command == "look":
        ok = command_look(args)
    else:
        ok = command_run(args).ok
    raise SystemExit(0 if ok else 1)


def cli() -> None:
    main(tyro.cli(Args))
