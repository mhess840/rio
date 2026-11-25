"""Run one graph on the Kassow task and score it with the twin's own wall check.

    python gap/run_graph.py GRAPH_DIR [--episode N] [--motion osc|curobo]
"""
import argparse, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os
os.environ.setdefault("KASSOW_TWIN", str(HERE.parent))
import kassow_task as kt
from kassow_tools import register_kassow_tools, register_debug_tools
import robosimstudio_bench as bench
from robosimstudio_policy_agent import SolutionGraph

ap = argparse.ArgumentParser()
ap.add_argument("graph")
ap.add_argument("--episode", type=int, default=0)
ap.add_argument("--motion", default="")
ap.add_argument("--debug", action="store_true")
ap.add_argument("--unprivileged", action="store_true", help="no sim.* tools: the graph sees cameras and the arm only")
ap.add_argument("--roll", default="held", help="held: the hand keeps the commanded roll about its axis (the pinch needs it)")
args = ap.parse_args()

env = kt.make_env(kt.make_task(graph=args.graph), episode=args.episode, renderer="auto" if args.unprivileged else "")
policy = SolutionGraph(env, graph="insert", motion=args.motion, roll=args.roll, privileged=not args.unprivileged,
                       task_tools=None if args.unprivileged else (register_debug_tools if args.debug else register_kassow_tools))
t = time.time()
result = bench.rollout(env, policy, episode_id=args.episode)  # rollout resets to episode 0 unless told
print(f"RESULT episode={args.episode} bench_success={result.success} steps={result.steps} wall={time.time()-t:.0f}s", flush=True)
print("RESULT placement", kt.score(env), flush=True)

import json
trace = policy.write_trace()
print("TRACE", trace, flush=True)
for span in policy.raw_spans():
    name = span.get("name") or span.get("node") or "?"
    out = span.get("output") or span.get("outputs") or span.get("result") or {}
    if isinstance(out, dict):
        keep = {k: out[k] for k in ("outcome", "reached", "position_error_m", "rotation_error_rad", "reason", "position", "rise_m", "held_offset_mm", "fraction_closed", "width_m") if k in out}
    else:
        keep = str(out)[:200]
    print("SPAN", name, json.dumps(keep, default=str)[:400], flush=True)
