"""Run a graph over many episodes, one after another, and report the success rate.

    python gap/batch.py GRAPH_DIR OUT.csv --episodes 1 20
Spread via env: KASSOW_TILT_SPREAD_DEG, KASSOW_YAW_SPREAD_DEG, KASSOW_SHIFT_MM.
"""
import argparse, csv, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); os.environ.setdefault("KASSOW_TWIN", str(HERE.parent))
import numpy as np
from scipy.spatial.transform import Rotation as R
import kassow_task as kt
from kassow_tools import register_kassow_tools
import robosimstudio_bench as bench
from robosimstudio_policy_agent import SolutionGraph

ap = argparse.ArgumentParser()
ap.add_argument("graph"); ap.add_argument("out")
ap.add_argument("--episodes", type=int, nargs=2, default=(1, 17))
ap.add_argument("--unprivileged", action="store_true")
args = ap.parse_args()
task = kt.make_task(graph=args.graph)
rows = []
for ep in range(*args.episodes):
    env = kt.make_env(task, episode=ep, renderer="auto" if args.unprivileged else "")
    env.reset()
    start = np.asarray(env["fan_box"].pose, float)
    tilt0 = np.degrees(np.arccos(np.clip(R.from_quat(start[3:]).as_matrix()[2, 2], -1, 1)))
    policy = SolutionGraph(env, graph="insert", roll="held", privileged=not args.unprivileged,
                           task_tools=None if args.unprivileged else register_kassow_tools)
    t = time.time()
    err = ""
    try:
        bench.rollout(env, policy, episode_id=ep)  # rollout resets to episode 0 unless told
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"[:200]
    trace = policy.trace if isinstance(getattr(policy, "trace", None), dict) else {}
    err = err or str(trace.get("graph_error", ""))[:200]
    est = {}
    try:
        tdir = Path(policy.write_trace()).parent / "node_data"
        for node in ("look", "refine"):
            f = tdir / f"grasp_sg.{node}" / "output.json"
            if f.exists():
                o = __import__("json").loads(f.read_text())
                est[f"{node}_tilt_deg"] = o.get("tilt_deg")
                if node == "refine":
                    est["used_wrist"] = o.get("used_wrist")
    except Exception:
        pass
    p = kt.score(env)
    row = dict(episode=ep, success=p["success"], task_tilt_deg=round(kt.episode_tilt(ep), 2),
               wing0_right_deg=round(float(np.degrees(kt.wing_angles(ep)["fold_0_right"])), 2),
               wing1_right_deg=round(float(np.degrees(kt.wing_angles(ep)["fold_1_right"])), 2),
               look_tilt_deg=est.get("look_tilt_deg"), refine_tilt_deg=est.get("refine_tilt_deg"), used_wrist=est.get("used_wrist"), start_tilt_deg=round(tilt0, 1),
               start_x_mm=round(1000 * start[0], 1), start_y_mm=round(1000 * start[1], 1),
               wall_a_mm=p["wall_clearance_mm"][0], wall_b_mm=p["wall_clearance_mm"][1], tilt_deg=p["tilt_deg"],
               wall_s=round(time.time() - t), error=err)
    rows.append(row)
    print("ROW", row, flush=True)
    with open(args.out, "w", newline="") as f:  # rewritten after every episode, so a long batch can be read while it runs
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    try:
        policy.close()
    except Exception:
        pass
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
wins = sum(r["success"] for r in rows)
lo, hi = bench.wilson_interval(wins, len(rows))
print(f"SUMMARY {wins}/{len(rows)} succeeded; 95% interval {lo:.0%} to {hi:.0%}", flush=True)
