"""How close do the gripper's fingers come to the tray (front rim, walls, floor, stopper) during the grasp? (real: fingers hit the front rim)

    python run/probe_rim_clearance.py GRAPH --episode 74 [--unprivileged] [--video run/rim_ep74.mp4]

Per control step: the finger/knuckle collision meshes' vertices in world, signed distance to each tray box
(negative = inside), the lowest finger point against the rim top. Then a close-up side view of the grasp phase.
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
sys.path.insert(0, str(TWIN / "gap"))
os.environ.setdefault("KASSOW_TWIN", str(TWIN))
import numpy as np
from scipy.spatial.transform import Rotation as R
import kassow_task as kt
import stage_hook
import robosimstudio_bench as bench
import robosimstudio as rss
from robosimstudio_policy_agent import SolutionGraph

ap = argparse.ArgumentParser()
ap.add_argument("graph")
ap.add_argument("--episode", type=int, default=74)
ap.add_argument("--unprivileged", action="store_true")
ap.add_argument("--video", default="")
ap.add_argument("--every", type=int, default=2)
ap.add_argument("--all", action="store_true", help="film the whole episode in real time, with the overview")
args = ap.parse_args()

env = kt.make_env(kt.make_task(graph=args.graph), episode=args.episode, renderer="auto" if args.unprivileged else "")
m = env.model
labels = [str(s).rsplit("/", 1)[-1] for s in m.body_label]
slabel = [str(s).rsplit("/", 1)[-1] for s in m.shape_label]
sbody = m.shape_body.numpy()
sxf = m.shape_transform.numpy()
sscale = m.shape_scale.numpy()

FINGER = [s for s in range(len(sbody)) if sbody[s] >= 0 and any(k in labels[sbody[s]] for k in ("finger", "knuckle"))
          and not slabel[s].endswith("_visual")]
OBST = {slabel[s]: s for s in range(len(sbody)) if slabel[s] in
        ("tray_floor", "tray_side_-1", "tray_side_1", "tray_end_-1", "tray_end_1", "pocket_divider", "foam_stopper")}
VERTS = {s: np.asarray(m.shape_source[s].vertices) * sscale[s] for s in FINGER}


def world_xf(bq, s):
    b = sbody[s]
    local = sxf[s]
    if b < 0:
        return local[:3], R.from_quat(local[3:])
    p, q = bq[b, :3], R.from_quat(bq[b, 3:])
    return p + q.apply(local[:3]), q * R.from_quat(local[3:])


def box_sdf(pts, s, bq):
    c, r = world_xf(bq, s)
    h = sscale[s]
    d = np.abs(r.inv().apply(pts - c)) - h
    out = np.linalg.norm(np.maximum(d, 0), axis=1)
    inside = np.minimum(d.max(axis=1), 0)
    return out + inside


states = []
count = {"n": 0}


def observe(env_, *_):
    count["n"] += 1
    states.append((count["n"], env_.state.body_q.numpy().copy(), env_.state.joint_q.numpy().copy(), stage_hook.CURRENT["node"] or "start"))


env.add_step_observer(observe)
policy = SolutionGraph(env, graph="insert", privileged=not args.unprivileged, roll="held",
                       task_tools=None if args.unprivileged else __import__("kassow_tools").register_kassow_tools)
t = time.time()
res = bench.rollout(env, policy, episode_id=args.episode)
print("rollout", res.success, f"{time.time()-t:.0f}s", flush=True)

rim_top = world_xf(states[0][1], OBST["tray_end_-1"])[0][2] + sscale[OBST["tray_end_-1"]][2]
per_node, trace = {}, []
for n, bq, _, node in states:
    pts = {s: world_xf(bq, s)[0] + world_xf(bq, s)[1].apply(VERTS[s]) for s in FINGER}
    allp = np.vstack(list(pts.values()))
    row = {"t": n / 50, "node": node, "lowest_below_rim_mm": round(1000 * (rim_top - allp[:, 2].min()), 1)}
    for name, o in OBST.items():
        dmin, who = 1e9, ""
        for s, p in pts.items():
            d = box_sdf(p, o, bq).min()
            if d < dmin:
                dmin, who = d, labels[sbody[s]]
        row[name] = (round(1000 * dmin, 1), who)
    trace.append(row)
    e = per_node.setdefault(node, {})
    e["lowest_below_rim_mm"] = max(e.get("lowest_below_rim_mm", -1e9), row["lowest_below_rim_mm"])
    for name in OBST:
        if name not in e or row[name][0] < e[name][0]:
            e[name] = row[name]
out = {"episode": args.episode, "tilt_deg": kt.episode_tilt(args.episode), "success": bool(res.success),
       "rim_top_world_z": float(rim_top), "min_clearance_mm_per_node (dist, finger)": per_node}
Path(HERE / f"rim_clearance_ep{args.episode}.json").write_text(json.dumps(out, indent=1))
Path(HERE / f"rim_clearance_ep{args.episode}_trace.json").write_text(json.dumps(trace))
print(json.dumps(out, indent=1), flush=True)

if args.video:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    c, _ = world_xf(states[0][1], OBST["tray_end_-1"])
    look = c + np.array([0.0, 0.07, 0.05])
    side = rss.CameraSpec(name="side", width=960, height=720, fov_y=40, eye=tuple(look + [0.55, 0.0, 0.03]), look_at=tuple(look))
    oblique = rss.CameraSpec(name="oblique", width=960, height=720, fov_y=40, eye=tuple(look + [0.30, -0.40, 0.25]), look_at=tuple(look))
    views = [side, oblique]
    if args.all:
        views.append(next(c for c in kt.twin.scene.cameras if c.name == "Gesamtansicht"))
    renderer = env.make_renderer(env.platform.renderer_for("")[0], cameras=views, channels=["rgb"])
    renderer.render(env.state)
    font = ImageFont.load_default(size=20)
    w = imageio.get_writer(args.video, fps=50 / args.every / (1 if args.all else 2), codec="libx264", quality=8, macro_block_size=8)
    tr = {r["t"]: r for r in trace}
    for n, bq, jq, node in states:
        if not args.all and not (node.startswith("grasp_sg") and node.split(".")[-1] in ("approach", "refine", "plan", "above", "reach", "close", "pull", "lift")):
            continue
        if n % args.every:
            continue
        env.state.joint_q.assign(jq); env.state.body_q.assign(bq); env.sync()
        shot = renderer.render(env.state)
        tiles = [Image.fromarray(np.asarray(shot[v.name]["rgb"])[..., :3]) for v in views]
        tiles = [t.resize((int(t.width * 540 / t.height), 540)) for t in tiles]
        canvas = Image.new("RGB", (sum(x.width for x in tiles), tiles[0].height + 60), (18, 18, 20))
        x = 0
        for tile in tiles:
            canvas.paste(tile, (x, 0)); x += tile.width
        r = tr[n / 50]
        ImageDraw.Draw(canvas).text((10, tiles[0].height + 8),
            f"t={n/50:5.1f}s  {node}   front rim: {r['tray_end_-1'][0]:6.1f} mm ({r['tray_end_-1'][1]})   "
            f"lowest finger below rim top: {r['lowest_below_rim_mm']:6.1f} mm", fill=(235, 235, 235), font=font)
        w.append_data(np.asarray(canvas))
    w.close()
    print("VIDEO", args.video)
