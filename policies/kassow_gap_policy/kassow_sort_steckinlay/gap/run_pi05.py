"""Zero-shot pi05 DROID on the Kassow task, wired exactly as the colleague's RoboLab client does it.

Contract (real2sim2real: policy/openpi-pi05/MODEL_CARD.md, RoboLab Pi0DroidJointposClient):
  request  observation/exterior_image_1_left, observation/wrist_image_left: uint8 HWC RGB,
           resize_with_pad to 224x224;  observation/joint_position: 7 joint radians;
           observation/gripper_position: closure fraction, 0 open -> 1 closed;  prompt.
  response actions (15, 8): 7 absolute joint targets + gripper closure; gripper binarised at 0.5;
           all 15 executed open loop before the next request.
  rate     RoboLab's DROID envs step actions at 15 Hz (dt 1/120, decimation 8); episodes 40-60 s.

Kassow mapping: exterior camera = `overview`, wrist camera = `wrist`, the 7 arm joints in order,
gripper closure = AG95 driver joint q / 0.93 (its closed stop). A closed command drives the driver
to 0.93, an open one to 0 (fully open). Server: policy/openpi-pi05 `serve_policy.py droid_base`.

    python gap/run_pi05.py OUT_DIR [--episodes 3] [--prompt "..."] [--port 8000]
"""
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); os.environ.setdefault("KASSOW_TWIN", str(HERE.parent))
import numpy as np
import imageio.v2 as imageio
from openpi_client import image_tools, websocket_client_policy
import kassow_task as kt
import robosimstudio_bench as bench

PROMPT = "pick up the box and insert it into the bottom right compartment of the crate"
POLICY_HZ = 15.0
HORIZON = 15
EPISODE_S = 60.0
CLOSED_Q = 0.93

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--prompt", default=PROMPT)
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--seconds", type=float, default=EPISODE_S)
ap.add_argument("--record", default="", help="mp4 of episode 0: Gesamtansicht, overview, wrist, rendered after the run")
ap.add_argument("--dry", action="store_true", help="no server: a stand-in that holds the current joints, to test the sim side")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

class _Hold:
    def infer(self, req):
        a = np.concatenate([req["observation/joint_position"], req["observation/gripper_position"]])
        return {"actions": np.tile(a, (HORIZON, 1))}


class _Retrying:
    """RoboLab's Pi0DroidJointposClient._infer_with_retry: reconnect and resend on a dropped connection
    (the first request after a server start compiles the model and can outlast the websocket keepalive)."""

    def __init__(self):
        self.client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    def infer(self, req, max_retries: int = 3):
        import websockets.exceptions as wse
        for attempt in range(max_retries):
            try:
                return self.client.infer(req)
            except (wse.ConnectionClosedError, wse.ConnectionClosedOK, OSError):
                if attempt + 1 >= max_retries:
                    raise
                print(f"connection lost, reconnecting ({attempt + 1}/{max_retries})", flush=True)
                self.client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)


client = _Hold() if args.dry else _Retrying()
task = kt.make_task()
cams = {c.name: c for c in kt.twin.scene.cameras}
summary = []


def _film(env, states, path, placement):
    from PIL import Image, ImageDraw, ImageFont
    allcams = {c.name: c for c in kt.twin.scene.cameras}
    allcams.update({c.name: c for c in env.cameras})
    views = [("Gesamtansicht", allcams["Gesamtansicht"]), ("overview (pi0.5 sieht)", allcams["overview"]),
             ("wrist (pi0.5 sieht)", allcams["wrist"])]
    rend = env.make_renderer(env.platform.renderer_for("")[0], cameras=[v for _, v in views], channels=["rgb"])
    rend.render(env.state)
    font = ImageFont.load_default(size=18)
    H = 360
    writer = imageio.get_writer(path, fps=10, codec="libx264", quality=7, macro_block_size=8)
    for t, jq, bq, stage in states:
        env.state.joint_q.assign(jq); env.state.body_q.assign(bq); env.sync()
        shot = rend.render(env.state)
        tiles = []
        for name, spec in views:
            img = Image.fromarray(np.asarray(shot[spec.name]["rgb"])[..., :3])
            img = img.resize((int(img.width * H / img.height), H))
            ImageDraw.Draw(img).text((8, 6), name, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            tiles.append(img)
        canvas = Image.new("RGB", (sum(x.width for x in tiles), H + 46), (18, 18, 20))
        x = 0
        for tile in tiles:
            canvas.paste(tile, (x, 0)); x += tile.width
        ImageDraw.Draw(canvas).text((10, H + 12), f"t = {t:5.1f} s     {stage}", fill=(235, 235, 235), font=font)
        writer.append_data(np.asarray(canvas))
    writer.close()
    rend.close()
    print("VIDEO", path, "placement", placement, flush=True)


for ep in range(args.episodes):
    env = kt.make_env(task, episode=ep)
    env.reset()
    hz = env.request.physics.control_hz
    labels = [str(s).rsplit("/", 1)[-1] for s in env.model.joint_label]
    qs = env.model.joint_q_start.numpy()
    arm_rows = list(env.arm("kassow").arm_coords)
    grip_row = int(qs[labels.index("left_outer_knuckle_joint")])
    from robosimstudio_real2sim_agent.physics import layout
    rows = layout(env)  # the twin's own target rows: rows["arm"], rows["grip"]

    # The env's cameras, not scene.py's: only these have the wrist camera bound to the flange body.
    cams = {c.name: c for c in env.cameras}
    # One renderer for both cameras: env.render() rebuilds its renderer on every camera switch (~3 s each).
    renderer = env.make_renderer(env.platform.renderer_for("")[0], cameras=[cams["overview"], cams["wrist"]], channels=["rgb"])
    renderer.render(env.state)  # the first frame only builds the stage

    def observe():
        q = env.state.joint_q.numpy()
        env.sync()
        shot = renderer.render(env.state)
        ext = np.asarray(shot["overview"]["rgb"])[..., :3]
        wrist = np.asarray(shot["wrist"]["rgb"])[..., :3]
        return ext, wrist, q[arm_rows].astype(np.float64), np.array([np.clip(q[grip_row] / CLOSED_Q, 0, 1)])

    frames, log, ever, t0 = [], [], False, time.time()
    steps = int(args.seconds * hz)
    chunk, t_req, states, n_req = None, 0.0, [], 0
    for n in range(steps):
        t = n / hz
        idx = int((t - t_req) * POLICY_HZ + 1e-9)  # zero-order hold: each action lasts 1/15 s
        if chunk is None or idx >= HORIZON:
            ext, wrist, jq, gq = observe()
            req = {"observation/exterior_image_1_left": image_tools.resize_with_pad(ext, 224, 224),
                   "observation/wrist_image_left": image_tools.resize_with_pad(wrist, 224, 224),
                   "observation/joint_position": jq, "observation/gripper_position": gq,
                   "prompt": args.prompt}
            chunk = np.asarray(client.infer(req)["actions"]).copy()
            chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
            t_req, idx = t, 0
            n_req += 1
            frames.append(np.concatenate([image_tools.resize_with_pad(ext, 224, 224),
                                          image_tools.resize_with_pad(wrist, 224, 224)], axis=1))
            log.append(dict(t=round(t, 2), joints=jq.round(3).tolist(), grip=float(gq[0]),
                            first_action=chunk[0].round(3).tolist()))
        a = chunk[idx]
        target = env.control.joint_target_q.numpy()
        target[rows["arm"]] = a[:7]
        target[rows["grip"]] = CLOSED_Q if a[7] > 0.5 else 0.0
        env.control.joint_target_q.assign(target)
        env.step_teleop()
        if args.record and ep == 0 and n % 5 == 0:
            states.append((t, env.state.joint_q.numpy().copy(), env.state.body_q.numpy().copy(),
                           f"pi0.5-DROID zero-shot   ·   Anfrage {n_req}, Aktion {idx + 1}/15   ·   Greifer {'zu' if a[7] > 0.5 else 'auf'}"))
        if n % int(hz / 2) == 0:
            p = kt.score(env)
            ever = ever or p["success"]
    p = kt.score(env)
    renderer.close()
    if states:
        _film(env, states, args.record, p)
    imageio.mimsave(out / f"ep{ep:02d}_policy_view.mp4", frames, fps=1)
    (out / f"ep{ep:02d}_log.json").write_text(json.dumps(dict(prompt=args.prompt, placement=p, ever_success=ever, requests=log), indent=1))
    row = dict(episode=ep, task_tilt_deg=round(kt.episode_tilt(ep), 2),
               wing0_right_deg=round(float(np.degrees(kt.wing_angles(ep)["fold_0_right"])), 2),
               wing1_right_deg=round(float(np.degrees(kt.wing_angles(ep)["fold_1_right"])), 2), success=p["success"], ever_success=ever, carton_center_m=p["center_m"], wall_s=round(time.time() - t0))
    summary.append(row)
    print("ROW", row, flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))  # rewritten every episode
wins = sum(r["success"] for r in summary)
lo, hi = bench.wilson_interval(wins, len(summary))
print(f"SUMMARY pi05_droid zero-shot: {wins}/{len(summary)} succeeded; 95% interval {lo:.0%} to {hi:.0%}", flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
