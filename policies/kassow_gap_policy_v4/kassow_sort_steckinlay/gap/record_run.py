"""Run a graph on the Kassow task and film it: overview, wrist and jev side by side, the running node overlaid.

    python gap/record_run.py GRAPH_DIR OUT.mp4 [--episode N] [--every 5]
"""
import argparse, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("KASSOW_TWIN", str(HERE.parent))
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import kassow_task as kt
import stage_hook
from kassow_tools import register_kassow_tools
import robosimstudio_bench as bench
from robosimstudio_policy_agent import SolutionGraph

ap = argparse.ArgumentParser()
ap.add_argument("graph"); ap.add_argument("out")
ap.add_argument("--episode", type=int, default=0)
ap.add_argument("--every", type=int, default=5, help="control steps per frame (50 Hz control)")
ap.add_argument("--unprivileged", action="store_true")
args = ap.parse_args()

env = kt.make_env(kt.make_task(graph=args.graph), episode=args.episode, renderer="auto" if args.unprivileged else "")
# The env's cameras where it has them: only these have the wrist camera bound to the flange body.
cams = {c.name: c for c in kt.twin.scene.cameras}
cams.update({c.name: c for c in env.cameras})
views = [("Gesamtansicht", cams["Gesamtansicht"]), ("wrist", cams["wrist"]), ("jev", cams["jev"])]
policy = SolutionGraph(env, graph="insert", roll="held", privileged=not args.unprivileged,
                       task_tools=None if args.unprivileged else register_kassow_tools)
H = 360
font = ImageFont.load_default(size=18) if hasattr(ImageFont, "load_default") else None
writer = imageio.get_writer(args.out, fps=50 / args.every, codec="libx264", quality=7, macro_block_size=8)
count = {"n": 0}


states = []


def capture(env_, *_):
    """Store the state only; rendering here would stall the graph's bus past its timeout."""
    count["n"] += 1
    if count["n"] % args.every:
        return
    stage = stage_hook.stage()
    states.append((count["n"], env_.state.joint_q.numpy().copy(), env_.state.body_q.numpy().copy(), stage))


env.add_step_observer(capture)
t = time.time()
result = bench.rollout(env, policy, episode_id=args.episode)  # rollout resets to episode 0 unless told
for _ in range(50):  # one more second of the carton settling
    env.step(None)
    capture(env)
placement = kt.score(env)
print(f"captured {len(states)} states in {time.time()-t:.0f}s; rendering", flush=True)
renderer = env.make_renderer(env.platform.renderer_for("")[0], cameras=[spec for _, spec in views], channels=["rgb"])
renderer.render(env.state)  # the first frame only builds the stage
for n, jq, bq, stage in states:
    env.state.joint_q.assign(jq)
    env.state.body_q.assign(bq)
    env.sync()
    shot = renderer.render(env.state)
    tiles = []
    for name, spec in views:
        img = Image.fromarray(np.asarray(shot[spec.name]["rgb"])[..., :3])
        img = img.resize((int(img.width * H / img.height), H))
        ImageDraw.Draw(img).text((8, 6), name, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(img)
    canvas = Image.new("RGB", (sum(t.width for t in tiles), H + 46), (18, 18, 20))
    x = 0
    for tile in tiles:
        canvas.paste(tile, (x, 0)); x += tile.width
    ImageDraw.Draw(canvas).text((10, H + 12), f"t = {n / 50:5.1f} s     {stage}", fill=(235, 235, 235), font=font)
    writer.append_data(np.asarray(canvas))
writer.close()
print(f"RESULT episode={args.episode} bench_success={result.success} steps={result.steps} wall={time.time()-t:.0f}s", flush=True)
print("RESULT placement", placement, flush=True)
print("VIDEO", args.out, flush=True)
