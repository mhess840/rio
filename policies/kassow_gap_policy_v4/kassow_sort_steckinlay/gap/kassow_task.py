"""The Kassow sort twin as a bench task, so a policy graph (GaP) can run on it.

Everything is taken from ``../scene.py`` rather than restated, so the task follows
the twin when the twin changes:

* the fixed cell (table, tray, foam rest, crate, corrugated insert) becomes the
  statics of a registered cell ``kassow_sort_cell``;
* the KR1018 + AG95 becomes the embodiment ``kr1018_ag95``;
* the twin's MuJoCo settings become the arrangement ``kassow_mujoco@v1``;
* the jev / wrist / overview cameras become the rig ``kassow_rig``;
* the carton is the task's only object, ``fan_box``.

Success is the twin's own wall check, ``placement(sim, SPACE)``. The task's
``(:goal ...)`` is only a coarse region around the bay so the bench can end an
episode; :func:`score` is the verdict that counts.
"""
from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TWIN = Path(__file__).resolve().parents[1]
if str(TWIN) not in sys.path:
    sys.path.insert(0, str(TWIN))

import scene as twin  # noqa: E402  (registers kassow_table and dh_ag95 on import)

import robosimstudio as rss  # noqa: E402
import robosimstudio_bench as bench  # noqa: E402
from robosimstudio.assetlib import register_asset  # noqa: E402
from robosimstudio.domains.rigid import Body  # noqa: E402
from robosimstudio.robots.registry import list_embodiments, register_embodiment  # noqa: E402
from robosimstudio.scene.registry import get_cell, list_cells, register_cell  # noqa: E402

SPACE = 1
"""The target bay: Space 1, the lowest right compartment seen from the robot."""

CELL = "kassow_sort_cell_v5"  # v5: 3/4 in front rim, upright stopper that sets the tilt; v4: solid 44 mm front rim the carton leans on (photos 2026-11-25); v3: measured crate and tray
ARRANGEMENT = "kassow_mujoco@v1"
RIG = "kassow_rig@v3"
JEV_TILT_DEG = float(os.environ.get("KASSOW_JEV_TILT_DEG", "0"))
"""Extra turn of the jev camera about its optical x axis. 0: the real camera was turned ~10.6 deg down on its
mount and recalibrated (scene.json, 2026-11-24), so the calibration already holds the turn."""
CARTON = "fan_box_carton"
STOPPER = "foam_stopper_block_v4"  # v2: the grey foam behind the carton, not a block in front of it

# The carton's start (agreed for the paper, 2026-11-24): tilt uniform in 23 deg +- TILT_RANGE_DEG, the same draw
# for every policy (seeded by the episode index). It sits in the black tray: bottom edge on the tray floor, front
# face leaning on the inner top edge of the solid front rim, and the grey foam behind it, pressed in as far as that tilt needs.
# KASSOW_TILT_RANGE_DEG=0 gives the demonstrated 23 deg start. The other spreads are for stress tests only.
TILT_RANGE_DEG = float(os.environ.get("KASSOW_TILT_RANGE_DEG", "10"))
TILT_SPREAD = float(os.environ.get("KASSOW_TILT_SPREAD_DEG", "0"))
YAW_SPREAD = float(os.environ.get("KASSOW_YAW_SPREAD_DEG", "0"))
TILT_DEG = (twin.START_TILT_DEG - TILT_SPREAD, twin.START_TILT_DEG + TILT_SPREAD)
YAW_DEG = (-1.45 - YAW_SPREAD, -1.45 + YAW_SPREAD)
SHIFT_M = float(os.environ.get("KASSOW_SHIFT_MM", "0")) / 1000
EPISODES = int(os.environ.get("KASSOW_EPISODES", "100"))
MAX_STEPS = int(os.environ.get("KASSOW_MAX_STEPS", "3000"))  # 60 s at 50 Hz

# How the carton rests (rim + floor + foam stopper) lives in scene.py, measured at the cell (2026-11-24).
TRAY_FLOOR_Z, RIM_Z, RIM_Y, CARTON_X = twin.TRAY_FLOOR_Z, twin.RIM_Z, twin.RIM_Y, twin.CARTON_X
CARTON_HALF = twin.CARTON_HALF
STOPPER_HALF = twin.FOAM_HALF

# The inlay's wings (sim_corrections_2026-11-24, "Variation the policy has to handle"): every fold starts bent by
# up to +-WING_RANGE_DEG from its design angle, drawn per wing and episode, and keeps that angle: its spring's
# rest angle is set to it (the folds are stiff, insert.xml: 1.5 N m/rad), so a creased wing does not spring back
# or sag, but still gives way when the carton pushes it. KASSOW_WING_RANGE_DEG=0 leaves the design angles.
WING_RANGE_DEG = float(os.environ.get("KASSOW_WING_RANGE_DEG", "10"))
FOLDS = [f"fold_{i}_{side}" for i in range(4) for side in ("left", "right")]


def _to_world(spec):
    """A twin static is in the work-surface frame; a cell's statics are in world."""
    x, y, z, *quat = (float(v) for v in spec.xform)
    return replace(spec, xform=(x, y, z + twin.height, *quat), world_xform=True)


def _tilted(cam):
    x = np.asarray(cam.xform, float)
    q = R.from_quat(x[3:7]) * R.from_euler("x", JEV_TILT_DEG, degrees=True)
    return replace(cam, xform=(*x[:3].tolist(), *q.as_quat().tolist()))


def _register() -> None:
    if CELL not in list_cells():
        # Every fixture of the twin but the foam rest: the foam is pressed to each episode's tilt (foam_stopper).
        statics = tuple(_to_world(s) for s in twin.scene._specs
                        if type(s).__name__ == "StaticSpec" and s.name != "foam_rest")
        register_cell(replace(get_cell("kassow_table"), name=CELL, statics=statics,
                              provenance="examples/live/twins/kassow_sort_steckinlay/scene.py"))
    if twin.robot.name not in list_embodiments():
        register_embodiment(twin.robot)
    # Re-registering the same spec is allowed; a clash raises, which is what we want to see.
    bench.register_arrangement(ARRANGEMENT, twin.scene.physics)
    bench.register_camera_rig(RIG, tuple(_tilted(c) if c.name == "jev" else c
                                         for c in twin.scene.cameras if c.name in ("jev", "wrist", "overview")))
    carton = next(s for s in twin.scene._specs if type(s).__name__ == "ObjectSpec")
    with contextlib.suppress(ValueError):  # the asset registry refuses a second copy
        register_asset(Body.from_spec(carton, name=CARTON))
    foam = next(s for s in twin.scene._specs if getattr(s, "name", "") == "foam_rest")
    stopper = replace(rss.box(name="foam_stopper", half=STOPPER_HALF, at=(0.0, 0.0, 0.0)), static=True,
                      friction=foam.friction, color=foam.color)
    with contextlib.suppress(ValueError):
        register_asset(Body.from_spec(stopper, name=STOPPER))


def carton_xform(tilt_deg: float, yaw_deg: float = -1.45, dx: float = 0.0, dy: float = 0.0) -> tuple:
    """The carton resting in the tray at ``tilt_deg`` from vertical (scene.carton_rest), work-surface frame
    (x, y, z, qx, qy, qz, qw)."""
    center, rot = twin.carton_rest(tilt_deg, yaw_deg)
    center = np.asarray(center) + [dx, dy, 0.0]
    return (*center.tolist(), *rot.as_quat().tolist())


def stopper_xform(carton) -> tuple:
    """The upright foam stopper behind the carton's bottom edge that holds it at its tilt (scene.stopper_rest);
    follows a shifted carton (stress tests) along y."""
    rot = R.from_quat(carton[3:7])
    tilt = float(np.degrees(np.arccos(np.clip(rot.apply([0, 0, 1])[2], -1, 1))))
    long_axis = rot.apply([1, 0, 0])
    yaw = float(np.degrees(np.arctan2(long_axis[1], long_axis[0])))
    center, srot = twin.stopper_rest(tilt, yaw)
    center = center + [float(carton[0]) - float(twin.carton_rest(tilt, yaw)[0][0]),
                       float(carton[1]) - float(twin.carton_rest(tilt, yaw)[0][1]), 0.0]
    return (*center.tolist(), *srot.as_quat().tolist())


def stopper_for_tilt_mm(tilt_deg: float) -> float:
    """Where the stopper's front face stands for a tilt, in mm behind the rim's inner face."""
    return 1000 * (twin.stopper_face_y(tilt_deg) - twin.RIM_Y)


def tilt_for_stopper_mm(mm_behind_rim: float) -> float:
    """The tilt a stopper whose front face is mm_behind_rim behind the rim's inner face gives the carton."""
    return twin.tilt_for_stopper(twin.RIM_Y + mm_behind_rim / 1000)


def episode_tilt(episode: int) -> float:
    """The tilt of an episode, the same for every policy: uniform in 23 +- TILT_RANGE_DEG, seeded by the episode."""
    if not TILT_RANGE_DEG:
        return float(twin.START_TILT_DEG)
    return float(np.random.default_rng(1000 + int(episode)).uniform(twin.START_TILT_DEG - TILT_RANGE_DEG,
                                                                     twin.START_TILT_DEG + TILT_RANGE_DEG))


def wing_angles(episode: int) -> dict:
    """The start angle [rad] of every fold for an episode, the same for every policy: uniform in +-WING_RANGE_DEG."""
    if not WING_RANGE_DEG:
        return {f: 0.0 for f in FOLDS}
    draw = np.random.default_rng(2000 + int(episode)).uniform(-WING_RANGE_DEG, WING_RANGE_DEG, len(FOLDS))
    return {f: float(np.radians(a)) for f, a in zip(FOLDS, draw)}


def apply_wings(env, episode: int) -> dict:
    """Bend every fold to its episode angle and make that its spring's rest angle. Call after each reset."""
    import mujoco
    import newton

    angles = wing_angles(episode)
    solver = env.scene.program.mujoco_solver
    m = solver.mj_model
    spring = solver.mjw_model.qpos_spring.numpy()
    labels = [str(x).rsplit("/", 1)[-1] for x in env.model.joint_label]
    starts = env.model.joint_q_start.numpy()
    q = env.state.joint_q.numpy()
    qd = env.state.joint_qd.numpy()
    dof_starts = env.model.joint_qd_start.numpy()
    for i in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        fold = next((f for f in FOLDS if name.endswith(f)), None)
        if fold is None:
            continue
        spring[:, m.jnt_qposadr[i]] = angles[fold]
        j = labels.index(fold)
        q[starts[j]] = angles[fold]
        qd[dof_starts[j]] = 0.0
    solver.mjw_model.qpos_spring.assign(spring)
    env.state.joint_q.assign(q)
    env.state.joint_qd.assign(qd)
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    return angles


def make_env(task, episode: int = 0, **kwargs):
    """bench.Env for an episode, whose every reset also bends the inlay's wings to that episode's angles."""
    env = bench.Env(task, episode=episode, **kwargs)
    plain_reset = env.reset

    def reset(episode_id=None, *a, **kw):
        out = plain_reset(episode_id, *a, **kw)
        env.wing_angles = apply_wings(env, env.episode.episode_id)
        if WING_RANGE_DEG:  # the observation of the reset predates the bend: take it again
            out = (env.observe(), out[1]) if isinstance(out, tuple) and len(out) == 2 else out
        return out

    env.reset = reset
    return env


@bench.register_sampler("kassow_carton_spread")
def carton_spread(task, episode: int, rng) -> dict:
    tilt = episode_tilt(episode)
    if TILT_SPREAD or YAW_SPREAD or SHIFT_M:  # stress tests only
        carton = carton_xform(rng.uniform(*TILT_DEG), rng.uniform(*YAW_DEG),
                              rng.uniform(-SHIFT_M, SHIFT_M), rng.uniform(-SHIFT_M, SHIFT_M))
    else:
        carton = carton_xform(tilt)
    return {"object_xforms": {"fan_box": carton, "foam_stopper": stopper_xform(carton)}}


def _bay_region() -> str:
    """An axis-aligned box around the bay in the surface frame, for the coarse goal."""
    c = twin.crate_origin + twin.crate_rotation.apply([0.145, 0.0, 0.089])
    # Space 1 sits at the crate's near end; widen generously, score() is the real test.
    return f"(bay (:ranges (({c[0]-0.06:.3f} {c[1]-0.08:.3f} {c[0]+0.06:.3f} {c[1]+0.08:.3f}))))"


def task_text(graph: str = "") -> str:
    artifacts = f'\n  (:artifacts (:graph insert "{graph}"))' if graph else ""
    return f"""
(define (problem kassow_insert_space{SPACE})
  (:language pick the fan carton from the tray and insert it upright into bay {SPACE} of the crate insert)
  (:staging (:scene {CELL}) (:embodiment {twin.robot.name}) (:physics {ARRANGEMENT}) (:cameras {RIG})
            (:max-steps {MAX_STEPS}) (:terminate-on-success false)
            (:episodes (:count {EPISODES}) (:sampler kassow_carton_spread) (:model-key-fields object_xforms)))
  (:objects fan_box - {CARTON} foam_stopper - {STOPPER})
  (:regions {_bay_region()})
  (:goal (once (hold-for 0.5 (and (>= (containment fan_box bay) 1.0) (<= (speed fan_box) 0.02)
                                  (> (hands-clear fan_box) 0.03))))){artifacts})
"""


def make_task(graph: str = ""):
    _register()
    return bench.task(task_text(graph), home=Path(__file__).resolve().parent)


def score(sim) -> dict:
    """The twin's own verdict: the carton between both walls of the bay, upright and at rest."""
    return twin.placement(sim, SPACE)
