"""How close does the robot (every collision geom: arm links, flange, spacer, gripper, fingers) come to the jev camera
rig (camera housing, head bracket, boom, stand) during a GaP episode? Joints recorded per control step, distances
in MuJoCo (assets/kr1018.xml with the rig added in the robot's base frame).

    python run/probe_jev_clearance.py GRAPH --episodes 22 74 [--unprivileged]
"""
import argparse, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; TWIN = HERE.parent
sys.path.insert(0, str(TWIN / "gap")); os.environ.setdefault("KASSOW_TWIN", str(TWIN))
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
import kassow_task as kt, stage_hook
import robosimstudio_bench as bench
from robosimstudio_policy_agent import SolutionGraph

ap = argparse.ArgumentParser(); ap.add_argument("graph"); ap.add_argument("--episodes", type=int, nargs="+", default=[74])
ap.add_argument("--unprivileged", action="store_true"); ap.add_argument("--every", type=int, default=2)
args = ap.parse_args()

# the rig in the robot's base frame
b = np.asarray(kt.twin.robot.base_offset, float); Tb_p, Tb_r = b[:3], R.from_quat(b[3:7])
spec = mj.MjSpec.from_file(str(TWIN / "assets" / "kr1018.xml"))
rig = []
for s in kt.twin.scene._specs:
    n = getattr(s, "name", "")
    if not n.startswith("jev"):
        continue
    x = np.asarray(s.xform, float); p = Tb_r.inv().apply(x[:3] - Tb_p); q = (Tb_r.inv() * R.from_quat(x[3:7])).as_quat()
    g = spec.worldbody.add_geom(name=f"rig_{n}", pos=p, quat=[q[3], q[0], q[1], q[2]])
    if n == "jev_stand":
        g.type = mj.mjtGeom.mjGEOM_CYLINDER; g.size = [s.shape.radius, s.shape.half_height, 0]
    else:
        g.type = mj.mjtGeom.mjGEOM_BOX; g.size = list(s.shape.half_extents)
    rig.append(f"rig_{n}")
# the wrist RealSense housing is drawn but does not collide in kr1018.xml (contype 0): counted here by name
m = spec.compile(); d = mj.MjData(m)
rig_ids = [m.geom(n).id for n in rig]
robot_ids = [g for g in range(m.ngeom) if g not in rig_ids and m.geom_bodyid[g] != 0
             and (m.geom_contype[g] or m.geom_conaffinity[g] or m.geom(g).name == "wrist_camera_housing")]
qnames = [m.joint(j).name for j in range(m.njnt)]

out = []
for ep in args.episodes:
    env = kt.make_env(kt.make_task(graph=args.graph), episode=ep, renderer="auto" if args.unprivileged else "")
    names = [str(s).rsplit("/", 1)[-1] for s in env.model.joint_label]; start = env.model.joint_q_start.numpy()
    idx = [int(start[names.index(n)]) for n in qnames]
    rec, cnt = [], {"n": 0}
    def obs(env_, *_):
        cnt["n"] += 1
        if cnt["n"] % args.every == 0:
            rec.append((cnt["n"] / 50, stage_hook.CURRENT["node"] or "start", env_.state.joint_q.numpy()[idx].copy()))
    env.add_step_observer(obs)
    pol = SolutionGraph(env, graph="insert", privileged=not args.unprivileged, roll="held",
                        task_tools=None if args.unprivileged else __import__("kassow_tools").register_kassow_tools)
    res = bench.rollout(env, pol, episode_id=ep)
    per_node = {}
    ft = np.zeros(6)
    for t, node, q in rec:
        d.qpos[:] = q; mj.mj_kinematics(m, d); mj.mj_collision(m, d)
        best = (1e9, "", "")
        for a in robot_ids:
            for r_ in rig_ids:
                dist = mj.mj_geomDistance(m, d, a, r_, 1.0, ft)
                if dist < best[0]:
                    best = (dist, m.body(m.geom_bodyid[a]).name, m.geom(r_).name)
        e = per_node.get(node)
        if e is None or best[0] < e[0]:
            per_node[node] = (round(1000 * best[0], 1), best[1], best[2], round(t, 1))
    row = {"episode": ep, "tilt_deg": kt.episode_tilt(ep), "success": bool(res.success),
           "min_mm": min(v[0] for v in per_node.values()), "per_node (mm, robot body, rig part, t)": per_node}
    print(json.dumps(row), flush=True); out.append(row); env.close()
(HERE / "jev_clearance.json").write_text(json.dumps(out, indent=1))
