"""A pose for the wrist camera from which it sees the whole carton, at every tilt of the range and lying flat.

Grid over camera places around the carton (distance, elevation, azimuth) and rolls about the optical axis. For
each: the flange and TCP pose it needs (wrist hand-eye pose_tcp from assets/scene.json), IK seeded from home
(kin.py), the carton's corners in the image with a margin, the fingers' outline kept clear of them, and the
joint change from home. Prints the best few and writes run/view_pose.json.
"""
import json, os, sys
from pathlib import Path
TWIN = Path(__file__).resolve().parents[1]
os.environ.setdefault("KASSOW_TWIN", str(TWIN))
sys.path.insert(0, str(TWIN / "gap")); sys.path.insert(0, str(TWIN / "gap/graphs/insert_v2/scripts"))
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
import calib, vision
from kin import kassow, TCP_OFFSET
from PIL import Image, ImageDraw

scene = json.loads((TWIN / "assets/scene.json").read_text())
W = scene["cameras"]["wrist"]; K = np.array([[W["fx"], 0, W["cx"]], [0, W["fy"], W["cy"]], [0, 0, 1]])
P = np.asarray(W["pose_tcp"], float); P_p, P_r = P[:3], R.from_quat(P[3:7])     # camera in the flange frame
home = np.asarray(scene["robot"]["home_q_sort"], float)
arm = kassow()
H = calib.H

# carton poses to keep in view: the range, and lying flat on the pocket floor
poses = [calib.carton_pose(t) for t in (13, 18, 23, 28, 33)]
c23 = calib.carton_pose(23)
flat = np.r_[c23[0], c23[1] + 0.03, H + kt_floor if (kt_floor := calib.kt.TRAY_FLOOR_Z) else 0, 0, 0, 0, 1]
flat[2] = H + calib.kt.TRAY_FLOOR_Z + calib.kt.CARTON_HALF[1]
flat[3:7] = R.from_euler("x", 90, degrees=True).as_quat()
poses.append(flat)
corners = np.vstack([vision.box_corners(p, vision.CARTON_HALF) for p in poses])
target = corners.mean(0)

# the fingers (open, as at the view) in the flange frame
m, d = arm.model, arm.data
d.qpos[:] = 0
for n in ("left_inner_knuckle_joint", "left_outer_knuckle_joint", "left_finger_joint", "right_inner_knuckle_joint",
          "right_outer_knuckle_joint", "right_finger_joint"):
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = 0.316
mj.mj_kinematics(m, d)
fl = arm.flange
Rf = d.xmat[fl].reshape(3, 3)
fpts = []
for g in range(m.ngeom):
    b = m.geom_bodyid[g]
    name = m.body(b).name
    if any(k in name for k in ("finger", "knuckle")) and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = (d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g]
        fpts.append((Rf.T @ (w - d.xpos[fl]).T).T)
fpts = np.vstack(fpts)[::7]


def look_rot(cam_p, roll):
    z = target - cam_p; z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0]); x = np.cross(-up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return R.from_matrix(np.c_[x, y, z]) * R.from_euler("z", roll, degrees=True)


def hull_mask(px, shape=(480, 640)):
    from scipy.spatial import ConvexHull
    img = Image.new("L", (shape[1], shape[0]), 0)
    try:
        h = ConvexHull(px); ImageDraw.Draw(img).polygon([tuple(px[i]) for i in h.vertices], fill=1)
    except Exception:
        pass
    return np.asarray(img, bool)


results = []
for dist in (0.30, 0.35, 0.40, 0.45):
    for el in (40, 50, 60, 70, 80):
        for az in range(-180, 180, 20):        # 0 = from the -y side (the robot's / overview's side), 180 = from behind
            dirh = R.from_euler("z", az, degrees=True).apply([0, -1, 0])
            cam_p = target + dist * (np.cos(np.radians(el)) * dirh + [0, 0, np.sin(np.radians(el))])
            for roll in range(0, 360, 90):
                cr = look_rot(cam_p, roll)
                px = vision.project(corners, cam_p, cr, K)
                loc = cr.inv().apply(corners - cam_p)
                if loc[:, 2].min() < 0.12 or px[:, 0].min() < 40 or px[:, 0].max() > 600 or px[:, 1].min() < 30 or px[:, 1].max() > 450:
                    continue
                fr = cr * P_r.inv(); fp = cam_p - fr.apply(P_p)                      # flange
                fing = vision.project(fp + fr.apply(fpts), cam_p, cr, K)
                inview = (fing[:, 0] > -200) & (fing[:, 0] < 840) & (fing[:, 1] > -200) & (fing[:, 1] < 680)
                if inview.any() and (hull_mask(fing[inview]) & hull_mask(px)).any():
                    continue
                tp = fp + fr.apply(TCP_OFFSET)
                q, pe, re = arm.ik(tp, fr, home, iters=200)
                if pe > 0.001 or re > 0.01:
                    continue
                # keep the flange and gripper well above the tray and crate
                if tp[2] - H < 0.25:
                    continue
                # how much of the carton the camera sees past the tray's walls, at 13, 23 and 33 deg
                cam = vision.Camera({"position": dict(zip("xyz", cam_p)), "rotation": dict(zip("xyzw", cr.as_quat()))}, K, (480, 640))
                occ = np.full((120, 160), np.inf)
                for oxf, oh in calib.tray_walls():
                    occ = np.minimum(occ, vision.box_depth(cam, oxf, oh, 0.25))
                vis = []
                for t in (13, 23, 33):
                    dd = vision.box_depth(cam, calib.carton_pose(t), vision.CARTON_HALF, 0.25)
                    vis.append(int(np.count_nonzero(np.isfinite(dd) & (dd < occ))) * 16)
                results.append(dict(vis_min_px=min(vis), vis=vis,dist=dist, el=el, az=az, roll=roll, dq=float(np.abs(q - home).max()), q=q.tolist(),
                                    tcp=[*tp.tolist(), *fr.as_quat().tolist()], cam=[*cam_p.tolist(), *cr.as_quat().tolist()],
                                    fill=float((px[:, 0].max() - px[:, 0].min()) * (px[:, 1].max() - px[:, 1].min()) / (640 * 480))))
print("feasible", len(results))
# prefer: the carton fills a good part of the image, little joint motion from home, a middle elevation
results.sort(key=lambda r: -r["vis_min_px"] * (1 - 0.1 * r["dq"]))
for r in results[:8]:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("q", "tcp", "cam")})
base = [r for r in results if r["az"] == -40 or r["az"] == -20]
print("best from the front for comparison:", max((r["vis_min_px"] for r in base), default=None))
(TWIN / "run/view_pose.json").write_text(json.dumps(results[:8], indent=1))
