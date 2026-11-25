"""Lengthen the AG95 fingers to the real gripper's (user's measurement 2026-11-25: flange to fingertips 9 in + 3 mm
fully open, 9 1/2 in + 3 mm at 0.7, 9 3/4 in + 3 mm at 0.5, 10 in + 3 mm at 0.3 and closed; the twin's are
25-35 mm shorter). The finger and pad geoms of both finger bodies move EXT_M along the hand's approach axis.
The linkage keeps the fingers parallel to it, so the shift is the same at every opening. Run it once, on the
file from run/before_finger_extension/.

    python run/apply_finger_extension.py
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

EXT_M = 0.030
path = Path(__file__).resolve().parents[1] / "assets" / "kr1018.xml"
m = mj.MjModel.from_xml_path(str(path))
d = mj.MjData(m)
mj.mj_forward(m, d)
z = d.xmat[m.body("end_effector").id].reshape(3, 3)[:, 2]
tree = ET.parse(path)
for b in tree.getroot().iter("body"):
    if b.get("name") in ("left_finger", "right_finger"):
        v = d.xmat[m.body(b.get("name")).id].reshape(3, 3).T @ z  # approach axis in this finger's frame
        for g in b.findall("geom"):
            p = np.array([float(x) for x in (g.get("pos") or "0 0 0").split()]) + EXT_M * v
            g.set("pos", " ".join(f"{x:.9g}" for x in p))
tree.write(path)
print("fingers lengthened by", EXT_M)
