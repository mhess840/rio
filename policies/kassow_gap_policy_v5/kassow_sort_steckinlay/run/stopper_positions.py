"""Stopper position -> carton tilt -> how far the carton stands out of the tray; stills of three positions.

    python run/stopper_positions.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gap"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R
import kassow_task as kt
import robosimstudio as rss
import robosimstudio_bench as bench

T = kt.twin
print("stopper face behind rim inner face [mm] | tilt [deg] | carton top above rim [mm] | top corner beyond outer front face [mm]")
for tilt in (13, 15.5, 18, 20.5, 23, 25.5, 28, 30.5, 33):
    c, rot = T.carton_rest(tilt)
    corners = np.array([c + rot.apply([sx * T.CARTON_HALF[0], sy * T.CARTON_HALF[1], sz * T.CARTON_HALF[2]])
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    print(f"{kt.stopper_for_tilt_mm(tilt):8.1f} | {tilt:5.1f} | {1000*(corners[:,2].max()-T.RIM_Z):5.1f} | "
          f"{1000*(T.TRAY_Y0-corners[:,1].min()):5.1f}")

SHOW = [13, 23, 33]


@bench.register_sampler("kassow_stopper_show")
def grid(task, episode, rng):
    c = kt.carton_xform(SHOW[episode]); return {"object_xforms": {"fan_box": c, "foam_stopper": kt.stopper_xform(c)}}


kt._register()
task = bench.task(kt.task_text().replace("kassow_carton_spread", "kassow_stopper_show").replace(f"(:count {kt.EPISODES})", "(:count 3)"),
                  home=Path(kt.__file__).parent)
font = ImageFont.load_default(size=24)
rows = []
for ep, tilt in enumerate(SHOW):
    env = kt.make_env(task, episode=ep); env.reset()
    for _ in range(100): env.step_teleop()
    look = np.array([T.tray_x, T.TRAY_Y0 + .06, .07 + T.height])
    side = rss.CameraSpec(name="side", width=900, height=600, fov_y=34, eye=tuple(look + [.55, 0, .02]), look_at=tuple(look))
    obl = rss.CameraSpec(name="obl", width=900, height=600, fov_y=40, eye=tuple(look + [.25, -.38, .28]), look_at=tuple(look))
    r = env.make_renderer(env.platform.renderer_for("")[0], cameras=[side, obl], channels=["rgb"])
    r.render(env.state); shot = r.render(env.state)
    tiles = [Image.fromarray(np.asarray(shot[n]["rgb"])[..., :3]) for n in ("side", "obl")]
    row = Image.new("RGB", (1800, 650), (18, 18, 20)); row.paste(tiles[0], (0, 0)); row.paste(tiles[1], (900, 0))
    p = np.asarray(env["fan_box"].pose, float)
    rest = np.degrees(np.arccos(np.clip(R.from_quat(p[3:]).as_matrix()[2, 2], -1, 1)))
    ImageDraw.Draw(row).text((12, 612), f"Stopper {kt.stopper_for_tilt_mm(tilt):5.1f} mm hinter dem Rand  ->  Neigung {rest:4.1f} deg",
                             fill=(235, 235, 235), font=font)
    rows.append(row); env.close()
sheet = Image.new("RGB", (1800, 650 * len(rows))); [sheet.paste(r_, (0, 650 * i)) for i, r_ in enumerate(rows)]
sheet.save(HERE / "stopper_positions.jpg", quality=90)
print("SHEET", HERE / "stopper_positions.jpg")
